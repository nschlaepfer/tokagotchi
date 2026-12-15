"""Infrastructure modules for serving, scheduling, and evaluation.

Exports are resolved lazily so lightweight helpers such as ``ollama_utils`` do
not require the optional OpenAI client at import time.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "EvalHarness",
    "LLMServer",
    "VRAMScheduler",
]


def __getattr__(name: str) -> Any:
    if name == "EvalHarness":
        from src.infra.eval_harness import EvalHarness

        return EvalHarness
    if name in ("LLMServer", "VLLMServer"):
        from src.infra.llm_server import LLMServer

        return LLMServer
    if name == "VRAMScheduler":
        from src.infra.vram_scheduler import VRAMScheduler

        return VRAMScheduler
    raise AttributeError(name)
