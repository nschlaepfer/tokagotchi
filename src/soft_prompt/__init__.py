"""Soft-prompt distillation: one trainable prompt per skill on a frozen student.

This package implements the method of *Composable Soft Prompt Distillation*
(CSPD, arXiv 2611.27376). Instead of updating the student's weights, each
skill gets a short block of trainable input vectors (a "soft prompt", 256
vectors by default) that is learned from verifier-accepted teacher traces.
Prompts for several skills can be concatenated at inference.

The implementation here is written independently from the paper's text. The
paper's reference code (github.com/UCSB-AI/CSPD) is CC BY-NC 4.0 and is not
copied into this MIT-licensed repository.

Modules
-------
``traces``
    Pick verified teacher traces from the pending buffer and group them by skill.
``layout``
    Token layout for one training example: where the soft prompt and the
    optional context prefix go, and which tokens carry the loss.
``compose``
    Saved-prompt registry and the context-cost check for composing prompts.
``schedule``
    Learning-rate schedule.
``trainer``
    The GPU training loop. It imports ``torch`` lazily and is never run by
    tests; everything else in this package is plain Python.

The loop is off by default (``soft_prompt.enabled: false``) and training also
requires the autonomous-SFT safety gate. See ``scripts/run_soft_prompt_loop.py``.
"""

from src.soft_prompt.compose import (
    CompositionPlan,
    SoftPromptRecord,
    list_soft_prompts,
    plan_composition,
)
from src.soft_prompt.layout import ExampleLayout, build_example_layout, choose_context_prefix
from src.soft_prompt.schedule import cosine_lr
from src.soft_prompt.traces import SkillDataset, select_training_examples

__all__ = [
    "CompositionPlan",
    "ExampleLayout",
    "SkillDataset",
    "SoftPromptRecord",
    "build_example_layout",
    "choose_context_prefix",
    "cosine_lr",
    "list_soft_prompts",
    "plan_composition",
    "select_training_examples",
]
