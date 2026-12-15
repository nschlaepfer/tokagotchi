"""Reject teacher replies that are not usable prompt genomes.

The teacher is asked for a JSON object whose ``system_prompt`` field is the
new prompt for the student. Sometimes it answers like a chat assistant instead
("I'd be happy to help... could you share the current prompt?"), or narrates
what it read in the repository. Saving that text as a genome lets a reply to
*us* become the student's system prompt, and because the tool instructions and
reasoning scaffold still carry the action format, such a genome can even score
well on the keyword heuristics. That is how a chat reply once became the
"best genome" in ``data/loop1_results/loop1_results.json``.

Every mutation path (the full GEPA engine and ``scripts/run_loop1_lite.py``)
runs the teacher's payload through :func:`validate_mutation_payload` and keeps
the parent genome when it fails.
"""

from __future__ import annotations

import re
from typing import Any

MIN_SYSTEM_PROMPT_CHARS = 40

# Openers a chat assistant uses when talking to the person who asked, not
# instructions written for the student agent.
_CONVERSATIONAL_OPENERS = re.compile(
    r"^\s*(?:"
    r"sure\b|certainly\b|of course\b|absolutely\b|great question\b|happy to help\b"
    r"|i(?:'d| would| will|'ll|'ve| have| can|'m happy| am happy)\b"
    r"|here(?: is|'s) (?:the|an|my|a) (?:improved|updated|new|revised|optimized)\b"
    r"|below is\b"
    r")",
    re.IGNORECASE,
)

# Requests for more input, or reports about the teacher's own session.
_CONVERSATIONAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "asks_for_input": re.compile(
        r"\b(?:could|can|would) you (?:please )?(?:share|provide|paste|send) (?:the|your|me)\b"
        r"|\bplease (?:share|provide|paste|send) (?:the|your|me)\b"
        r"|\bwhat (?:specifically |exactly )?(?:do|would) you (?:need|want|like)\b"
        r"|\blet me know\b"
        r"|\bwhich (?:option|one|approach) (?:do|would) you\b",
        re.IGNORECASE,
    ),
    "refers_to_requester": re.compile(
        r"\b(?:the |your )?(?:current )?system prompt (?:that )?you (?:want|would like|need)\b"
        r"|\bi(?:'ve| have) (?:reviewed|looked at|read|analyzed|inspected)\b",
        re.IGNORECASE,
    ),
    "cites_source_lines": re.compile(r"\blines? \d+\s*[-–]\s*\d+\b", re.IGNORECASE),
}


class MutationRejected(ValueError):
    """Raised when a teacher payload cannot be used as a mutated genome."""

    def __init__(self, issues: list[str], preview: str = "") -> None:
        self.issues = issues
        self.preview = preview
        detail = f": {preview!r}" if preview else ""
        super().__init__(f"teacher mutation rejected ({', '.join(issues)}){detail}")


def find_conversational_issues(text: str, *, check_trailing_question: bool = True) -> list[str]:
    """Return issue codes for text that reads as a chat reply, not a prompt.

    ``check_trailing_question`` flags text that ends on a question mark. It is
    on for the system prompt, and off for scaffolds and hints, which can
    legitimately end on a self-check question for the student.
    """
    issues: list[str] = []
    stripped = text.strip()
    if not stripped:
        return issues
    if _CONVERSATIONAL_OPENERS.match(stripped):
        issues.append("conversational_opener")
    for code, pattern in _CONVERSATIONAL_PATTERNS.items():
        if pattern.search(stripped):
            issues.append(code)
    if check_trailing_question and stripped.endswith("?"):
        issues.append("ends_with_question")
    return issues


def validate_mutation_payload(
    data: Any,
    *,
    max_prompt_length: int = 4000,
    optional_text_fields: tuple[str, ...] = (
        "tool_instructions",
        "cot_scaffold",
        "error_recovery_hints",
    ),
) -> dict[str, Any]:
    """Check a teacher's mutation payload and return it unchanged if usable.

    Raises :class:`MutationRejected` when the payload is not a JSON object,
    lacks a real ``system_prompt``, or any prompt field reads as a
    conversational reply to the requester.
    """
    if not isinstance(data, dict) or not data:
        raise MutationRejected(["not_a_json_object"])

    system_prompt = data.get("system_prompt")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise MutationRejected(["missing_system_prompt"])

    issues: list[str] = []
    stripped = system_prompt.strip()
    if len(stripped) < MIN_SYSTEM_PROMPT_CHARS:
        issues.append("system_prompt_too_short")
    if len(stripped) > max_prompt_length:
        issues.append("system_prompt_too_long")
    issues.extend(f"system_prompt:{code}" for code in find_conversational_issues(stripped))

    for field_name in optional_text_fields:
        value = data.get(field_name)
        if value is None:
            continue
        if not isinstance(value, str):
            issues.append(f"{field_name}:not_a_string")
            continue
        issues.extend(
            f"{field_name}:{code}"
            for code in find_conversational_issues(value, check_trailing_question=False)
        )

    if issues:
        raise MutationRejected(issues, preview=stripped[:120])
    return data
