"""Deprecated import path for the Ollama-backed LLM server.

The module was named for vLLM, but the project serves the student through
Ollama. Use :mod:`src.infra.llm_server` instead.
"""

from src.infra.llm_server import LLMServer, ServerStatus

VLLMServer = LLMServer

__all__ = ["LLMServer", "ServerStatus", "VLLMServer"]
