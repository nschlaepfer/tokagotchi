"""Orchestrator modules for teacher-driven self-improvement loops."""


def __getattr__(name: str):
    if name == "BudgetExhaustedError":
        from src.orchestrator.budget_tracker import BudgetExhaustedError
        return BudgetExhaustedError
    if name == "BudgetTracker":
        from src.orchestrator.budget_tracker import BudgetTracker
        return BudgetTracker
    if name == "ExperimentGit":
        from src.orchestrator.experiment_git import ExperimentGit
        return ExperimentGit
    if name == "MasterLoop":
        from src.orchestrator.master_loop import MasterLoop
        return MasterLoop
    if name in ("TeacherClient", "OpusClient"):
        from src.orchestrator.teacher_client import TeacherClient
        return TeacherClient
    if name in ("TeacherResponse", "OpusResponse"):
        from src.orchestrator.teacher_client import TeacherResponse
        return TeacherResponse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BudgetExhaustedError",
    "BudgetTracker",
    "ExperimentGit",
    "MasterLoop",
    "TeacherClient",
    "TeacherResponse",
]
