"""Select teacher traces for soft-prompt training and group them by skill.

CSPD trains each soft prompt on teacher responses that a verifier accepted.
In tokagotchi the closest equivalents in the pending buffer are:

* records whose metadata carries ``verified: true`` or ``judge_passed: true``
  (for producers that run a TaskJudge or other verifier), and
* usage-flywheel records with ``review_status: "accepted"``, which a person
  reviewed before they were promoted.

Loop 2's teacher-corrected traces (``failure_mode: "teacher_corrected"``)
carry no verification flag, so they are left out unless
``include_unverified_teacher_traces`` is set. The paper reports that mixed
supervision still recovers most of the gap (90.5% vs 96.1% with correct-only
traces), so the option is there, but verified-only is the default.

SDPO records are the student's own re-evaluations rather than teacher output
and are never used. Private or sensitive records are never used.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

TEACHER_SOURCES = frozenset({"codex", "claude", "teacher"})


@dataclass
class SkillDataset:
    """Training examples for one skill's soft prompt."""

    skill: str
    examples: list[dict[str, Any]] = field(default_factory=list)
    sources: Counter = field(default_factory=Counter)

    def __len__(self) -> int:
        return len(self.examples)


def load_pending_records(path: str | Path) -> list[dict[str, Any]]:
    """Read pending-buffer JSONL records (``{"example": ..., "metadata": ...}``).

    Lines that are not valid JSON objects are skipped with a warning.
    """
    path = Path(path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping unreadable pending record at %s:%d", path, line_no)
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def verification_status(metadata: dict[str, Any], *, include_unverified_teacher_traces: bool = False) -> str:
    """Return ``"verified"`` when a record may be used, else the reason it may not."""
    if metadata.get("is_private") or metadata.get("is_sensitive"):
        return "private_or_sensitive"
    if metadata.get("training_consent") == "no_training":
        return "no_training_consent"

    source = str(metadata.get("source", "")).lower()
    if source == "sdpo":
        return "not_teacher_trace"

    if metadata.get("verified") is True or metadata.get("judge_passed") is True:
        return "verified"
    if source == "usage_flywheel":
        return "verified" if metadata.get("review_status") == "accepted" else "not_reviewed"

    is_teacher = source in TEACHER_SOURCES or metadata.get("failure_mode") == "teacher_corrected"
    if is_teacher:
        return "verified" if include_unverified_teacher_traces else "unverified_teacher_trace"
    return "unknown_source"


def _messages_with_response(example: dict[str, Any]) -> list[dict[str, str]] | None:
    messages = example.get("messages") if isinstance(example, dict) else None
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    cleaned: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            return None
        cleaned.append({"role": str(msg.get("role", "")), "content": msg["content"]})
    last = cleaned[-1]
    if last["role"] != "assistant" or not last["content"].strip():
        return None
    return cleaned


def select_training_examples(
    records: Iterable[dict[str, Any]],
    *,
    skill_key: str = "task_type",
    include_unverified_teacher_traces: bool = False,
) -> tuple[dict[str, SkillDataset], Counter]:
    """Group usable records by skill.

    Returns ``(datasets, skipped)`` where ``skipped`` counts records left out,
    keyed by reason.
    """
    datasets: dict[str, SkillDataset] = {}
    skipped: Counter = Counter()

    for record in records:
        metadata = record.get("metadata") or {}
        status = verification_status(
            metadata,
            include_unverified_teacher_traces=include_unverified_teacher_traces,
        )
        if status != "verified":
            skipped[status] += 1
            continue

        messages = _messages_with_response(record.get("example") or {})
        if messages is None:
            skipped["no_assistant_response"] += 1
            continue

        skill = str(metadata.get(skill_key) or "unknown")
        dataset = datasets.setdefault(skill, SkillDataset(skill=skill))
        dataset.examples.append({"messages": messages, "metadata": metadata})
        dataset.sources[str(metadata.get("source", "unknown"))] += 1

    return datasets, skipped
