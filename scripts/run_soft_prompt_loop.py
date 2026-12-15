#!/usr/bin/env python3
"""CLI for the soft-prompt distillation loop (CSPD, arXiv 2611.27376).

Subcommands::

    # CPU only: which skills have enough verified teacher traces, and what
    # the composed prompts would cost in context. Reads data/pending.jsonl.
    python scripts/run_soft_prompt_loop.py plan

    # CPU only: check that saved prompts can be composed, in order.
    python scripts/run_soft_prompt_loop.py compose code_debugging info_gathering

    # GPU: train one soft prompt per skill on the frozen student. Refused
    # unless soft_prompt.enabled is true AND the autonomous-SFT safety gate
    # passes (the same gate Loop 2 SFT uses).
    python scripts/run_soft_prompt_loop.py train --skill code_debugging

This loop is not wired into ``master_loop`` or ``run_all``; it runs only
when started by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import MasterConfig, load_config  # noqa: E402
from src.orchestrator.safety_gates import SafetyGateError, require_autonomous_sft_enabled  # noqa: E402
from src.soft_prompt.compose import list_soft_prompts, plan_composition  # noqa: E402
from src.soft_prompt.traces import load_pending_records, select_training_examples  # noqa: E402

logger = logging.getLogger("run_soft_prompt_loop")

# Rough characters-per-token figure used only for the CPU plan's estimates.
_CHARS_PER_TOKEN_ESTIMATE = 4


class SoftPromptLoopDisabled(RuntimeError):
    """Raised when training is requested while soft_prompt.enabled is false."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Soft-prompt distillation loop (CSPD).")
    parser.add_argument("--config", type=str, default="config", help="Configuration directory")
    parser.add_argument(
        "--pending",
        type=str,
        default="",
        help="Pending-buffer JSONL (default: <data_dir>/pending.jsonl)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("plan", help="Report usable traces per skill (CPU only)")

    compose = sub.add_parser("compose", help="Check composing saved prompts (CPU only)")
    compose.add_argument("skills", nargs="+", help="Skills in order; the last sits closest to the question")

    train = sub.add_parser("train", help="Train soft prompts (GPU; gated)")
    train.add_argument("--skill", action="append", default=[], help="Skill to train (repeatable)")
    train.add_argument("--base-model", type=str, default="", help="Defaults to model.hf_model_path")
    return parser.parse_args(argv)


def _pending_path(cfg: MasterConfig, override: str) -> Path:
    return Path(override) if override else Path(cfg.data_dir) / "pending.jsonl"


def build_plan(cfg: MasterConfig, pending_path: Path) -> dict:
    """CPU dry run: what training would use, without loading a model."""
    sp = cfg.soft_prompt
    records = load_pending_records(pending_path)
    datasets, skipped = select_training_examples(
        records,
        skill_key=sp.skill_key,
        include_unverified_teacher_traces=sp.include_unverified_teacher_traces,
    )
    wanted = set(sp.skills)
    skills = []
    for name in sorted(datasets):
        ds = datasets[name]
        chars = [sum(len(m["content"]) for m in ex["messages"]) for ex in ds.examples]
        est_tokens = [c // _CHARS_PER_TOKEN_ESTIMATE + sp.num_virtual_tokens for c in chars]
        skills.append({
            "skill": name,
            "examples": len(ds),
            "selected": (not wanted or name in wanted),
            "enough_examples": len(ds) >= sp.min_examples_per_skill,
            "sources": dict(ds.sources),
            "est_examples_over_max_seq_length": sum(1 for t in est_tokens if t > sp.max_seq_length),
        })

    trainable = [s for s in skills if s["selected"] and s["enough_examples"]]
    num_ctx = cfg.model.ollama_num_ctx
    soft_tokens = sp.num_virtual_tokens * len(trainable)
    return {
        "enabled": sp.enabled,
        "pending_path": str(pending_path),
        "records": len(records),
        "skipped": dict(skipped),
        "skills": skills,
        "trainable_skills": [s["skill"] for s in trainable],
        "context_if_all_composed": {
            "soft_tokens": soft_tokens,
            "num_ctx": num_ctx,
            "fraction": round(soft_tokens / num_ctx, 4) if num_ctx else None,
            "within_budget": soft_tokens <= sp.max_context_fraction * num_ctx,
        },
    }


def build_composition(cfg: MasterConfig, skills: list[str]) -> dict:
    sp = cfg.soft_prompt
    saved = {r.skill: r for r in list_soft_prompts(sp.output_dir)}
    missing = [s for s in skills if s not in saved]
    plan = plan_composition(
        [saved[s] for s in skills if s in saved],
        num_ctx=cfg.model.ollama_num_ctx,
        max_context_fraction=sp.max_context_fraction,
    )
    result = plan.to_dict()
    if missing:
        result["issues"] = result["issues"] + ["missing:" + ",".join(missing)]
        result["ok"] = False
    return result


def check_training_allowed(cfg: MasterConfig) -> None:
    """Refuse training unless the loop is enabled and the SFT safety gate passes."""
    if not cfg.soft_prompt.enabled:
        raise SoftPromptLoopDisabled(
            "soft_prompt.enabled is false. Set it in config/soft_prompt.yaml to train."
        )
    require_autonomous_sft_enabled(cfg)


def run_training(cfg: MasterConfig, pending_path: Path, skills: list[str], base_model: str) -> list[dict]:
    check_training_allowed(cfg)
    from src.soft_prompt.trainer import train_skill_prompt

    sp = cfg.soft_prompt
    datasets, _ = select_training_examples(
        load_pending_records(pending_path),
        skill_key=sp.skill_key,
        include_unverified_teacher_traces=sp.include_unverified_teacher_traces,
    )
    targets = skills or sp.skills or sorted(datasets)
    results = []
    for skill in targets:
        ds = datasets.get(skill)
        if ds is None or len(ds) < sp.min_examples_per_skill:
            logger.warning("Skipping %s: %d verified examples", skill, len(ds) if ds else 0)
            continue
        record = train_skill_prompt(
            ds,
            sp,
            base_model_path=base_model or cfg.model.hf_model_path,
            output_dir=sp.output_dir,
            max_seq_length=sp.max_seq_length,
        )
        results.append({"skill": record.skill, "path": record.path, "examples": record.num_examples})
    return results


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    pending = _pending_path(cfg, args.pending)

    if args.command == "plan":
        result: object = build_plan(cfg, pending)
    elif args.command == "compose":
        result = build_composition(cfg, args.skills)
    else:
        try:
            result = run_training(cfg, pending, args.skill, args.base_model)
        except (SoftPromptLoopDisabled, SafetyGateError) as exc:
            logger.error("Training refused: %s", exc)
            return 2

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
