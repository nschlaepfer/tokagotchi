"""Async teacher-model client for Codex-first and optional Claude Code calls.

Uses ``codex exec`` by default and can still route through ``claude -p`` when
``TeacherConfig.provider`` is set to ``"claude"``.

This module was previously ``src.orchestrator.opus_client``; that module now
re-exports these names for compatibility.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import TeacherConfig
from src.models import (
    TraceAnalysis,
    Trajectory,
)
from src.orchestrator.budget_tracker import BudgetTracker

logger = logging.getLogger(__name__)

# Claude Code reads piped stdin together with the -p prompt
# (``cat file | claude -p "query"``), so long prompts go on stdin with this
# short instruction as the positional prompt.
_STDIN_PROMPT = "Follow the instructions provided on standard input."

# ---------------------------------------------------------------------------
# Response container
# ---------------------------------------------------------------------------


@dataclass
class TeacherResponse:
    """Parsed response from a single teacher CLI call."""

    raw_json: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    session_id: str = ""
    duration_seconds: float = 0.0
    is_error: bool = False
    error_message: str = ""


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class TeacherClient:
    """Async wrapper around the configured teacher CLI.

    Configs default to Codex/GPT-6.2 Sol; Claude Code remains available by
    setting ``provider: "claude"``.

    Parameters
    ----------
    config:
        Teacher configuration (provider, budget limits, model, session dir, etc.).
    budget_tracker:
        Shared budget tracker instance for cost accounting.
    max_retries:
        Number of retries on transient failures (timeout, non-zero exit).
    base_backoff:
        Initial backoff in seconds for exponential retry delay.
    """

    def __init__(
        self,
        config: TeacherConfig | None = None,
        budget_tracker: BudgetTracker | None = None,
        max_retries: int = 3,
        base_backoff: float = 2.0,
    ) -> None:
        self.config = config or TeacherConfig()
        self.budget = budget_tracker or BudgetTracker(
            hourly_limit_usd=self.config.hourly_budget_usd,
            daily_limit_usd=self.config.daily_budget_usd,
            persist_path=Path(self.config.session_dir) / "budget_state.json",
        )
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self._call_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Core CLI invocation
    # ------------------------------------------------------------------

    async def query(
        self,
        prompt: str,
        *,
        tools: list[str] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_budget_usd: float | None = None,
        session_id: str | None = None,
        max_turns: int | None = None,
    ) -> TeacherResponse:
        """Send a prompt to the configured teacher provider and return a response.

        Parameters
        ----------
        prompt:
            The user-turn text to send.
        tools:
            Optional list of tool names. Claude Code gets only these tools
            (``--tools``) and runs them without prompting (``--allowedTools``).
        json_schema:
            If provided, passed via ``--json-schema`` to constrain output.
        max_budget_usd:
            Per-call accounting cap. Claude can pass this to the CLI; Codex uses
            subscription auth, so the value is tracked only for observability.
        session_id:
            Session ID for ``--resume`` to continue a conversation.
        max_turns:
            Maximum agentic turns (``--max-turns``).
        """
        budget = max_budget_usd or self.config.default_max_budget_per_call_usd
        turns = max_turns or self.config.default_max_turns

        # Pre-flight budget check
        if not self.budget.can_spend(budget, loop_id="query"):
            return TeacherResponse(
                is_error=True,
                error_message="Budget pre-check failed: would exceed limits",
            )

        try:
            cmd, stdin_text = self._build_command(
                prompt=prompt,
                tools=tools,
                json_schema=json_schema,
                max_budget_usd=budget,
                session_id=session_id,
                max_turns=turns,
            )
        except Exception as exc:  # noqa: BLE001
            return TeacherResponse(is_error=True, error_message=str(exc))

        response = await self._run_with_retries(cmd, stdin_text=stdin_text, budget_usd=budget, loop_id="query")
        return response

    # ------------------------------------------------------------------
    # High-level methods
    # ------------------------------------------------------------------

    async def correct_trace(self, trajectory: Trajectory) -> TraceAnalysis:
        """Perform trace surgery: identify and correct faulty steps.

        Similar to :meth:`analyze_trace` but focuses on producing concrete
        corrected step content that can be used as training signal.
        """
        schema = {
            "type": "object",
            "properties": {
                "trajectory_id": {"type": "string"},
                "failure_step": {"type": ["integer", "null"]},
                "diagnosis": {"type": "string"},
                "corrected_steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step_idx": {"type": "integer"},
                            "action_type": {"type": "string"},
                            "action_content": {"type": "string"},
                            "reasoning": {"type": "string"},
                        },
                        "required": ["step_idx", "action_type", "action_content"],
                    },
                },
                "overall_assessment": {"type": "string"},
            },
            "required": ["trajectory_id", "corrected_steps", "overall_assessment"],
        }

        prompt = (
            "You are performing trace surgery on an agent trajectory. Identify every "
            "step that was incorrect or sub-optimal and provide a corrected version. "
            "Focus on producing actionable corrections, not just commentary.\n\n"
            f"```json\n{json.dumps(asdict(trajectory), default=str)}\n```"
        )

        resp = await self.query(prompt, json_schema=schema, max_budget_usd=0.50)
        if resp.is_error:
            logger.error("correct_trace failed: %s", resp.error_message)
            return TraceAnalysis(trajectory_id=trajectory.trajectory_id)

        data = resp.raw_json
        return TraceAnalysis(
            trajectory_id=data.get("trajectory_id", trajectory.trajectory_id),
            failure_step=data.get("failure_step"),
            diagnosis=data.get("diagnosis", ""),
            corrected_steps=data.get("corrected_steps", []),
            overall_assessment=data.get("overall_assessment", ""),
        )

    # ------------------------------------------------------------------
    # CLI command builder
    # ------------------------------------------------------------------

    def _build_command(
        self,
        prompt: str,
        *,
        tools: list[str] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_budget_usd: float = 0.50,
        session_id: str | None = None,
        max_turns: int = 10,
    ) -> tuple[list[str], str | None]:
        """Build the configured teacher CLI argument list.

        Returns (cmd, stdin_text) — if the prompt is long (>4000 chars),
        it's piped via stdin to avoid Windows command-line length limits.
        """
        provider = self.config.provider.lower()
        stdin_text: str | None = None

        if provider == "codex":
            codex_prompt = _format_prompt_for_schema(prompt, json_schema)
            model = self.config.model or "gpt-6.2-sol"
            effort = self.config.model_reasoning_effort or "medium"
            cmd = [
                "codex",
                "exec",
                "--model",
                model,
                "-c",
                f'model_reasoning_effort="{effort}"',
                "--sandbox",
                "read-only",
            ]

            if len(codex_prompt) > 4000:
                cmd.append("-")
                stdin_text = codex_prompt
            else:
                cmd.append(codex_prompt)

            return cmd, stdin_text

        if provider != "claude":
            raise ValueError(
                f"Unsupported teacher provider '{self.config.provider}'. "
                "Use 'codex' or 'claude'."
            )

        cli_cmd = _resolve_claude_cli()  # returns a list like ["node", "cli.js"]

        model_args: list[str] = []
        if self.config.model:
            model_args.extend(["--model", self.config.model])
        if self.config.model_reasoning_effort:
            model_args.extend(["--effort", self.config.model_reasoning_effort])

        # Windows has ~8191 char command-line limit; use stdin for safety at 4000
        if len(prompt) > 4000:
            cmd = [
                *cli_cmd,
                *model_args,
                "-p", _STDIN_PROMPT,  # the full prompt arrives on stdin
                "--output-format", "json",
                "--max-turns", str(max_turns),
                "--max-budget-usd", f"{max_budget_usd:.2f}",
            ]
            stdin_text = prompt
        else:
            cmd = [
                *cli_cmd,
                *model_args,
                "-p", prompt,
                "--output-format", "json",
                "--max-turns", str(max_turns),
                "--max-budget-usd", f"{max_budget_usd:.2f}",
            ]

        # Restrict tool usage: by default no tools (pure text generation)
        # to prevent the model from trying to write files or use agents.
        # ``--tools`` limits which tools exist; ``--allowedTools`` only
        # auto-approves, so it alone never disabled anything.
        if tools:
            tool_list = ",".join(tools)
            cmd.extend(["--tools", tool_list, "--allowedTools", tool_list])
        else:
            cmd.extend(["--tools", ""])

        if json_schema:
            cmd.extend(["--json-schema", json.dumps(json_schema)])

        if session_id:
            cmd.extend(["--resume", session_id])

        return cmd, stdin_text

    # ------------------------------------------------------------------
    # Subprocess runner with retries
    # ------------------------------------------------------------------

    async def _run_with_retries(
        self,
        cmd: list[str],
        *,
        stdin_text: str | None = None,
        budget_usd: float,
        loop_id: str,
    ) -> TeacherResponse:
        """Execute *cmd* with exponential-backoff retries on failure."""
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            start = time.monotonic()
            try:
                response = await self._execute(cmd, stdin_text=stdin_text)
                response.duration_seconds = time.monotonic() - start

                # Record cost
                if not response.is_error and response.cost_usd > 0:
                    self.budget.record_spend(
                        amount_usd=response.cost_usd,
                        loop_id=loop_id,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        metadata={"cmd_preview": " ".join(cmd[:6])},
                    )

                self._log_call(cmd, response, attempt)
                return response

            except asyncio.TimeoutError:
                last_error = f"Timeout on attempt {attempt}"
                logger.warning(last_error)
            except Exception as exc:  # noqa: BLE001
                last_error = f"Attempt {attempt} failed: {exc}"
                logger.warning(last_error)

            if attempt < self.max_retries:
                backoff = self.base_backoff * (2 ** (attempt - 1))
                logger.info("Retrying in %.1fs...", backoff)
                await asyncio.sleep(backoff)

        return TeacherResponse(is_error=True, error_message=f"All retries exhausted. Last: {last_error}")

    async def _execute(self, cmd: list[str], *, stdin_text: str | None = None) -> TeacherResponse:
        """Run a single teacher CLI invocation and parse its output."""
        timeout = 300  # 5 minutes

        # Resolve the executable on PATH (e.g. ``codex.cmd`` on Windows) at
        # launch time; ``_build_command`` keeps the bare name for readability.
        exe = shutil.which(cmd[0]) or cmd[0]
        proc = await asyncio.create_subprocess_exec(
            exe,
            *cmd[1:],
            stdin=asyncio.subprocess.PIPE if stdin_text else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdin_bytes = stdin_text.encode("utf-8") if stdin_text else None
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input=stdin_bytes), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise

        stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

        if proc.returncode != 0:
            return TeacherResponse(
                is_error=True,
                error_message=f"CLI exited with code {proc.returncode}: {stderr or stdout}",
            )

        if self.config.provider.lower() == "codex":
            return self._parse_text_output(stdout)

        # Parse the JSON output from claude --output-format json
        return self._parse_cli_output(stdout)

    def _parse_cli_output(self, stdout: str) -> TeacherResponse:
        """Parse the JSON blob emitted by ``claude -p --output-format json``."""
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            return TeacherResponse(
                is_error=True,
                error_message=f"Failed to parse CLI JSON output: {stdout[:500]}",
            )

        # The CLI JSON envelope typically has 'result', 'cost_usd', 'session_id', etc.
        # Extract the structured result (may itself be JSON if --json-schema was used).
        result = data.get("result", data)
        text = ""
        raw_json: dict[str, Any] = {}

        if isinstance(result, str):
            text = result
            # Attempt to parse if it looks like JSON
            try:
                raw_json = json.loads(result)
            except (json.JSONDecodeError, TypeError):
                raw_json = {}
        elif isinstance(result, dict):
            raw_json = result
            text = json.dumps(result)
        else:
            text = str(result)

        # Cost: CLI uses "total_cost_usd" (or fallback "cost_usd")
        cost = data.get("total_cost_usd", data.get("cost_usd", 0.0))

        # Usage: CLI uses "input_tokens" / "output_tokens" in usage dict
        usage = data.get("usage", {})
        prompt_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        completion_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))

        # Check for CLI-level error
        is_error = data.get("is_error", False)
        error_message = ""
        if is_error:
            error_message = data.get("error", data.get("result", "Unknown CLI error"))
            if isinstance(error_message, dict):
                error_message = json.dumps(error_message)

        return TeacherResponse(
            raw_json=raw_json,
            text=text,
            cost_usd=float(cost) if cost else 0.0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            session_id=data.get("session_id", ""),
            is_error=is_error,
            error_message=str(error_message) if is_error else "",
        )

    def _parse_text_output(self, stdout: str) -> TeacherResponse:
        """Parse plain-text CLI output, extracting a JSON object when present."""
        text = stdout.strip()
        return TeacherResponse(
            raw_json=extract_json_object(text),
            text=text,
            cost_usd=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            session_id="",
            is_error=False,
            error_message="",
        )

    # ------------------------------------------------------------------
    # Debug logging
    # ------------------------------------------------------------------

    def _log_call(self, cmd: list[str], response: TeacherResponse, attempt: int) -> None:
        """Append a record to the in-memory call log for debugging."""
        entry = {
            "timestamp": time.time(),
            "cmd_preview": " ".join(cmd[:6]),
            "attempt": attempt,
            "cost_usd": response.cost_usd,
            "duration_s": response.duration_seconds,
            "is_error": response.is_error,
            "error_message": response.error_message,
            "session_id": response.session_id,
        }
        self._call_log.append(entry)
        logger.debug("Teacher call: %s", json.dumps(entry))

    @property
    def call_log(self) -> list[dict[str, Any]]:
        """Return a copy of the call log for inspection."""
        return list(self._call_log)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _format_prompt_for_schema(prompt: str, json_schema: dict[str, Any] | None) -> str:
    """Add a plain-language JSON schema instruction for providers without a schema flag."""
    if not json_schema:
        return prompt

    schema_text = json.dumps(json_schema, indent=2, sort_keys=True)
    return (
        f"{prompt}\n\n"
        "Return ONLY valid JSON. Do not include markdown fences, commentary, or prose.\n"
        "The JSON must satisfy this JSON Schema:\n"
        f"{schema_text}"
    )


def extract_json_object(text: str) -> dict[str, Any]:
    """Best-effort extraction of the first JSON object from plain text."""
    stripped = text.strip()
    if not stripped:
        return {}

    try:
        data = json.loads(stripped)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            data = json.loads(fence_match.group(1))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            pass

    start = stripped.find("{")
    if start < 0:
        return {}

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = stripped[start:idx + 1]
                try:
                    data = json.loads(candidate)
                    return data if isinstance(data, dict) else {}
                except json.JSONDecodeError:
                    return {}

    return {}


_CLAUDE_CLI_CMD: list[str] | None = None


def _resolve_claude_cli() -> list[str]:
    """Find the ``claude`` CLI and return the command list to invoke it.

    On Windows, ``.cmd`` shims hang when invoked via ``create_subprocess_exec``,
    so we bypass the wrapper and call ``node cli.js`` directly.

    Returns a list like ``["node", "/path/to/cli.js"]`` or ``["claude"]``.
    """
    global _CLAUDE_CLI_CMD
    if _CLAUDE_CLI_CMD is not None:
        return _CLAUDE_CLI_CMD

    import os
    import sys

    if sys.platform == "win32":
        # On Windows, find the actual Node.js entry point to avoid .CMD wrapper issues
        npm_dir = os.path.expandvars(r"%APPDATA%\npm")
        cli_js = os.path.join(npm_dir, "node_modules", "@anthropic-ai", "claude-code", "cli.js")

        if os.path.isfile(cli_js):
            node = shutil.which("node") or "node"
            _CLAUDE_CLI_CMD = [node, cli_js]
            return _CLAUDE_CLI_CMD

        # Fallback: try the .cmd via shell
        cmd_path = os.path.join(npm_dir, "claude.cmd")
        if os.path.isfile(cmd_path):
            _CLAUDE_CLI_CMD = [cmd_path]
            return _CLAUDE_CLI_CMD

    # Non-Windows or fallback
    found = shutil.which("claude")
    _CLAUDE_CLI_CMD = [found] if found else ["claude"]
    return _CLAUDE_CLI_CMD
