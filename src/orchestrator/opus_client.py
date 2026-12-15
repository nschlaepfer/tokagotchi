"""Deprecated import path for the teacher client.

The client moved to :mod:`src.orchestrator.teacher_client` when Codex became
the default teacher. These aliases keep older scripts and notebooks working.
"""

from src.orchestrator.teacher_client import (
    TeacherClient,
    TeacherResponse,
    extract_json_object,
)

OpusClient = TeacherClient
OpusResponse = TeacherResponse

__all__ = [
    "OpusClient",
    "OpusResponse",
    "TeacherClient",
    "TeacherResponse",
    "extract_json_object",
]
