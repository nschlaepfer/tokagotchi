"""Saved soft prompts and the context cost of composing them.

At inference, CSPD concatenates the chosen skills' prompts with no separator,
in order ``P1 ... Pk``, so the last prompt in the list sits closest to the
question. Each prompt costs its full length in context: with the student's
``num_ctx`` of 2048, four 256-vector prompts take half of the window before
the system text, user turn or answer. :func:`plan_composition` checks that
cost before anything is loaded.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

META_FILENAME = "meta.json"
TENSOR_FILENAME = "soft_prompt.pt"


@dataclass(frozen=True)
class SoftPromptRecord:
    """Metadata of one trained soft prompt, as saved next to its tensor."""

    skill: str
    path: str
    num_virtual_tokens: int
    hidden_size: int = 0
    base_model: str = ""
    num_examples: int = 0
    created_at: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_meta(cls, directory: Path, meta: dict[str, Any]) -> "SoftPromptRecord":
        known = {"skill", "num_virtual_tokens", "hidden_size", "base_model", "num_examples", "created_at"}
        return cls(
            skill=str(meta.get("skill", directory.name)),
            path=str(directory),
            num_virtual_tokens=int(meta.get("num_virtual_tokens", 0)),
            hidden_size=int(meta.get("hidden_size", 0)),
            base_model=str(meta.get("base_model", "")),
            num_examples=int(meta.get("num_examples", 0)),
            created_at=str(meta.get("created_at", "")),
            extra={k: v for k, v in meta.items() if k not in known},
        )


def list_soft_prompts(output_dir: str | Path) -> list[SoftPromptRecord]:
    """List saved soft prompts under ``output_dir`` (one folder per skill)."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    records: list[SoftPromptRecord] = []
    for meta_path in sorted(root.glob(f"*/{META_FILENAME}")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Skipping unreadable soft-prompt metadata: %s", meta_path)
            continue
        if isinstance(meta, dict):
            records.append(SoftPromptRecord.from_meta(meta_path.parent, meta))
    return records


@dataclass
class CompositionPlan:
    """Result of checking a list of soft prompts against the context window."""

    skills: list[str]
    soft_tokens: int
    num_ctx: int
    max_context_fraction: float
    issues: list[str] = field(default_factory=list)

    @property
    def remaining_context(self) -> int:
        return max(self.num_ctx - self.soft_tokens, 0)

    @property
    def context_fraction(self) -> float:
        return self.soft_tokens / self.num_ctx if self.num_ctx else 1.0

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(
            remaining_context=self.remaining_context,
            context_fraction=round(self.context_fraction, 4),
            ok=self.ok,
        )
        return data


def plan_composition(
    records: Sequence[SoftPromptRecord],
    *,
    num_ctx: int,
    max_context_fraction: float = 0.5,
) -> CompositionPlan:
    """Check that ``records`` can be composed, in the given order.

    The order is kept: the last record's prompt is placed closest to the
    question. Problems are listed in ``issues`` rather than raised, so a
    caller can report all of them at once.
    """
    skills = [r.skill for r in records]
    soft_tokens = sum(r.num_virtual_tokens for r in records)
    plan = CompositionPlan(
        skills=skills,
        soft_tokens=soft_tokens,
        num_ctx=num_ctx,
        max_context_fraction=max_context_fraction,
    )

    if not records:
        plan.issues.append("no_prompts")
        return plan
    duplicates = sorted({s for s in skills if skills.count(s) > 1})
    if duplicates:
        plan.issues.append("duplicate_skills:" + ",".join(duplicates))
    hidden_sizes = {r.hidden_size for r in records if r.hidden_size}
    if len(hidden_sizes) > 1:
        plan.issues.append("hidden_size_mismatch")
    base_models = {r.base_model for r in records if r.base_model}
    if len(base_models) > 1:
        plan.issues.append("base_model_mismatch")
    if soft_tokens >= num_ctx:
        plan.issues.append("no_room_left_in_context")
    elif soft_tokens > max_context_fraction * num_ctx:
        plan.issues.append("context_budget_exceeded")
    return plan
