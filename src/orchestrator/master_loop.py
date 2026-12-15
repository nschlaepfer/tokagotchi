"""Top-level orchestrator that schedules all three self-improvement loops.

MasterLoop runs continuously, coordinating:
- Loop 1 (GEPA): prompt evolution (continuous)
- Loop 2 (distillation): SFT when the pending buffer is ready
- Loop 3 (RL): overnight Tree-GRPO + DAPO training
- Periodic evaluation against benchmark tasks
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.arena.docker_manager import create_arena_manager
from src.config import MasterConfig, load_config
from src.curriculum.sec_engine import SECEngine
from src.infra.eval_harness import EvalHarness
from src.infra.vllm_server import VLLMServer
from src.infra.vram_scheduler import VRAMScheduler
from src.loop1_gepa import GEPAEngine, create_seed_genome, load_population
from src.loop2_distill import (
    MentorSession,
    PendingBuffer,
    SFTLauncher,
    TraceCollector,
    TraceSurgeon,
)
from src.loop2_distill.sdpo_reevaluator import SDPOReevaluator
from src.loop3_rl import RLRunner
from src.models import EvalResult, PromptGenome, TaskSpec
from src.orchestrator.budget_tracker import BudgetTracker
from src.orchestrator.experiment_git import ExperimentGit
from src.orchestrator.teacher_client import TeacherClient
from src.orchestrator.safety_gates import (
    SafetyGateError,
    require_autonomous_rl_enabled,
    require_autonomous_sft_enabled,
    require_checkpoint_promotion_enabled,
)
from src.rewards import CompositeReward
from src.infra import wandb_tracker

logger = logging.getLogger(__name__)


class MasterLoop:
    """Orchestrates all three self-improvement loops.

    Parameters
    ----------
    config:
        Fully merged MasterConfig.
    """

    def __init__(self, config: MasterConfig) -> None:
        self.config = config
        self._shutdown_event = asyncio.Event()
        self._tasks: list[asyncio.Task[Any]] = []

        # Status tracking
        self._loop_status: dict[str, str] = {
            "loop1_gepa": "idle",
            "loop2_distill": "idle",
            "loop3_rl": "idle",
            "eval": "idle",
        }
        self._metrics: dict[str, Any] = {}
        self._start_time: float = 0.0

        # Subsystems (initialized in _init_subsystems)
        self.budget_tracker: BudgetTracker | None = None
        self.teacher_client: TeacherClient | None = None
        self.vllm_server: VLLMServer | None = None
        self.vram_scheduler: VRAMScheduler | None = None
        self.arena_manager: Any | None = None  # DockerManager or SubprocessManager
        self.curriculum: SECEngine | None = None
        self.composite_reward: CompositeReward | None = None
        self.experiment_git: ExperimentGit | None = None
        self.eval_harness: EvalHarness | None = None

        # Codex bridge for offloading diagnosis/review to GPT-5.6 Sol
        self._codex: Any | None = None
        try:
            from src.infra.codex_bridge import CodexBridge
            self._codex = CodexBridge(
                cwd=Path(config.data_dir).parent,
                model=config.codex.model,
                effort=config.codex.model_reasoning_effort,
            )
        except Exception:
            pass

        # Meta-Harness trace store (filesystem-based diagnostic history)
        self._trace_store: Any | None = None
        try:
            from src.infra.trace_store import TraceStore
            self._trace_store = TraceStore(base_dir=Path(config.data_dir) / "traces")
        except Exception:
            pass

        # Stagnation tracking for curriculum generation
        self._stagnation_count: int = 0
        self._last_best_score: float = 0.0
        self._pending_curriculum_job: str | None = None

        # Loop-specific engines
        self._gepa_engine: GEPAEngine | None = None
        self._trace_collector: TraceCollector | None = None
        self._trace_surgeon: TraceSurgeon | None = None
        self._sdpo_reevaluator: SDPOReevaluator | None = None
        self._pending_buffer: PendingBuffer | None = None
        self._sft_launcher: SFTLauncher | None = None
        self._rl_runner: RLRunner | None = None

        # Current best genome
        self._best_genome: PromptGenome | None = None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Main async entry point. Runs until SIGINT/SIGTERM or fatal error."""
        self._start_time = time.time()
        logger.info("MasterLoop starting up")

        # Install signal handlers
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._signal_handler)
            except NotImplementedError:
                # Windows does not support add_signal_handler; fall back to
                # signal.signal which works cross-platform for these signals.
                signal.signal(sig, lambda s, f: self._signal_handler())

        try:
            await self._init_subsystems()

            # Launch concurrent loops
            self._tasks = [
                asyncio.create_task(self._run_loop1(), name="loop1_gepa"),
                asyncio.create_task(self._run_loop2(), name="loop2_distill"),
                asyncio.create_task(self._run_loop3(), name="loop3_rl"),
                asyncio.create_task(self._run_eval(), name="eval_periodic"),
                asyncio.create_task(self._run_status_reporter(), name="status"),
            ]

            # Wait for shutdown signal or any task to raise
            done, _ = await asyncio.wait(
                self._tasks,
                return_when=asyncio.FIRST_EXCEPTION,
            )

            # If a task failed, log it
            for task in done:
                if task.exception() and not self._shutdown_event.is_set():
                    logger.error(
                        "Task %s failed: %s",
                        task.get_name(),
                        task.exception(),
                    )

        except asyncio.CancelledError:
            logger.info("MasterLoop cancelled")
        finally:
            await self._shutdown()

    # ------------------------------------------------------------------
    # Subsystem initialisation
    # ------------------------------------------------------------------

    async def _init_subsystems(self) -> None:
        """Create and wire up all subsystem instances."""
        cfg = self.config
        data_dir = Path(cfg.data_dir)

        # Budget tracker
        self.budget_tracker = BudgetTracker(
            hourly_limit_usd=cfg.teacher.hourly_budget_usd,
            daily_limit_usd=cfg.teacher.daily_budget_usd,
            persist_path=data_dir / "budget_state.json",
        )

        # Teacher client (Codex by default, Claude optional)
        self.teacher_client = TeacherClient(
            config=cfg.teacher,
            budget_tracker=self.budget_tracker,
        )

        # Ollama-backed LLM server (VLLMServer name kept for compatibility)
        self.vllm_server = VLLMServer(cfg.model)

        # VRAM scheduler
        self.vram_scheduler = VRAMScheduler(self.vllm_server)

        # Arena is fail-closed: Docker is required unless unsafe host execution
        # is explicitly enabled in config.safety.
        self.arena_manager = create_arena_manager(
            allow_unsafe_host_execution=cfg.safety.allow_unsafe_host_execution,
        )
        logger.info("Arena backend: %s", type(self.arena_manager).__name__)

        # Curriculum
        self.curriculum = SECEngine(task_bank_path=data_dir / "task_bank.json")

        # Rewards
        self.composite_reward = CompositeReward(weights=cfg.reward_weights)

        # Git tracking
        self.experiment_git = ExperimentGit(repo_path=".")
        await self.experiment_git.init_repo()

        # Eval harness
        self.eval_harness = EvalHarness()

        # Loop 1 — GEPA
        seed_tasks = self.eval_harness.load_benchmark_tasks(
            str(data_dir / "curriculum" / "seed_tasks.json"),
            require_valid=True,
        )
        _, benchmark_source = self._resolve_benchmark_path()
        if benchmark_source == "seed_holdout_fallback":
            loop1_tasks, eval_tasks = self._split_seed_holdout(seed_tasks)
            logger.warning(
                "No separate benchmark tasks found; using deterministic seed holdout "
                "(train=%d eval=%d)",
                len(loop1_tasks),
                len(eval_tasks),
            )
        else:
            loop1_tasks = seed_tasks
        if getattr(cfg.loop1, "use_dspy_gepa", False):
            from src.loop1_gepa.dspy_gepa_engine import DspyGEPAEngine
            self._gepa_engine = DspyGEPAEngine(
                config=cfg,
                teacher_client=self.teacher_client,
                vllm_server=self.vllm_server,
                arena_manager=self.arena_manager,
                tasks=loop1_tasks,
                data_dir=data_dir / "loop1_gepa",
            )
            logger.info("Loop 1 engine: DspyGEPAEngine (real DSPy GEPA)")
        else:
            self._gepa_engine = GEPAEngine(
                config=cfg,
                teacher_client=self.teacher_client,
                vllm_server=self.vllm_server,
                arena_manager=self.arena_manager,
                tasks=loop1_tasks,
                data_dir=data_dir,
            )
            logger.info("Loop 1 engine: GEPAEngine (custom)")

        # Loop 2 — Distillation
        self._trace_collector = TraceCollector()
        self._trace_surgeon = TraceSurgeon()
        self._sdpo_reevaluator = SDPOReevaluator()
        self._pending_buffer = PendingBuffer(
            config=cfg.loop2,
            persist_path=data_dir / "pending.jsonl",
        )
        self._pending_buffer.load()  # Restore examples from previous runs
        self._sft_launcher = SFTLauncher(
            output_dir=data_dir / "checkpoints",
        )

        # Loop 3 — RL
        self._rl_runner = RLRunner(
            config=cfg.loop3,
            output_dir=data_dir / "checkpoints" / "loop3",
        )

        # Load or create best genome
        pop_path = data_dir / "loop1_gepa" / "population.json"
        if pop_path.exists():
            population = load_population(pop_path)
            if population:
                self._best_genome = max(
                    population,
                    key=lambda g: g.scores.get("success_rate", 0.0),
                )
        if self._best_genome is None:
            self._best_genome = create_seed_genome()

        # Enter serving phase so Loop 1 can run
        await self.vram_scheduler.enter_serving_phase()

        logger.info("All subsystems initialized")

        # Initialize wandb tracking
        wandb_tracker.init(
            project="tokagotchi",
            name=f"run-{time.strftime('%Y%m%d-%H%M')}",
            config={
                "model": self.config.model.name,
                "gpu": "RTX 5090 32GB",
                "loop1_enabled": True,
                "loop2_sdpo": True,
                "loop3_overnight": True,
            },
            tags=["tokagotchi", self.config.model.name.split("/")[-1]],
        )

    # ------------------------------------------------------------------
    # Loop 1: GEPA (continuous prompt evolution)
    # ------------------------------------------------------------------

    async def _run_loop1(self) -> None:
        """Run Loop 1 (GEPA) continuously in the background."""
        assert self._gepa_engine is not None
        self._loop_status["loop1_gepa"] = "running"
        logger.info("Loop 1 (GEPA) started")

        try:
            await self._gepa_engine.initialize()

            while not self._shutdown_event.is_set():
                try:
                    # Run a batch of iterations
                    await self._gepa_engine.run(n_iterations=10)

                    # Update best genome
                    status = self._gepa_engine.get_status()
                    self._metrics["loop1"] = status
                    self._refresh_best_genome_from_loop1()

                    # Yield control briefly
                    await asyncio.sleep(1.0)

                except Exception:
                    logger.exception("Loop 1 iteration error")
                    await asyncio.sleep(30.0)

        except asyncio.CancelledError:
            pass
        finally:
            self._loop_status["loop1_gepa"] = "stopped"
            logger.info("Loop 1 (GEPA) stopped")

    # ------------------------------------------------------------------
    # Loop 2: Distillation (buffer-triggered SFT)
    # ------------------------------------------------------------------

    async def _run_loop2(self) -> None:
        """Monitor the pending buffer and trigger SFT when ready."""
        assert self._pending_buffer is not None
        assert self._trace_collector is not None
        assert self._sft_launcher is not None
        assert self.vram_scheduler is not None
        assert self.vllm_server is not None

        self._loop_status["loop2_distill"] = "monitoring"
        logger.info("Loop 2 (distillation) started — monitoring buffer")

        try:
            while not self._shutdown_event.is_set():
                try:
                    # Check if buffer is ready for training
                    if self._pending_buffer.is_ready():
                        logger.info("Loop 2: buffer ready — triggering SFT")
                        self._loop_status["loop2_distill"] = "training"

                        try:
                            require_autonomous_sft_enabled(self.config)
                        except SafetyGateError as exc:
                            logger.error("Loop 2 SFT blocked by safety gate: %s", exc)
                            self._loop_status["loop2_distill"] = "blocked_by_safety_gate"
                            await asyncio.sleep(60.0)
                            continue

                        # Codex training data review (non-blocking)
                        await self._codex_review_training_data()

                        # Read training examples transactionally; clear only
                        # after successful serving-model promotion.
                        training_data = self._pending_buffer.peek_training_batch()

                        # Transition to training phase (stop Ollama serving)
                        await self.vram_scheduler.enter_training_phase()

                        try:
                            # Use HF model path for training (not Ollama tag)
                            hf_model = str(Path(self.config.model.hf_model_path).resolve())
                            if not Path(hf_model).exists():
                                hf_model = str(Path(".") / self.config.model.hf_model_path)
                            checkpoint_path = await self._sft_launcher.launch_training(
                                training_data=training_data,
                                config=self.config.loop2,
                                base_model_path=hf_model,
                            )
                            logger.info("Loop 2: SFT complete — adapter at %s", checkpoint_path)
                        finally:
                            # Free any leftover PyTorch GPU memory before export/serving
                            self._free_training_vram()

                        # Export to Ollama in a SEPARATE subprocess (clean VRAM)
                        promotion_succeeded = False
                        try:
                            require_checkpoint_promotion_enabled(self.config)
                            ollama_name = await self._sft_launcher.export_to_ollama(
                                base_model_path=hf_model,
                                adapter_path=checkpoint_path,
                                ollama_model_name="tokagotchi:latest",
                                ollama_base_model=self.config.model.base_ollama_model,
                                quantization="q4_k_m",
                            )
                            self.config.model.name = ollama_name
                            self.vllm_server.config.name = ollama_name
                            self._metrics["serving_model"] = ollama_name
                            logger.info("Loop 2: Serving updated model %s", ollama_name)
                            self._pending_buffer.clear()
                            self._pending_buffer.save()
                            promotion_succeeded = True
                        except SafetyGateError as exc:
                            logger.error("Loop 2: checkpoint promotion blocked by safety gate: %s", exc)
                            self._loop_status["loop2_distill"] = "blocked_by_safety_gate"
                        except Exception:
                            logger.exception("Loop 2: Export failed — adapter saved at %s", checkpoint_path)
                            # Delegate diagnosis to Codex if available
                            await self._codex_diagnose(
                                f"GGUF export failed after SFT training. "
                                f"Adapter at {checkpoint_path}, base model at {hf_model}. "
                                f"Check the latest log for the traceback and diagnose the root cause."
                            )

                        # Commit results via git
                        if self.experiment_git and promotion_succeeded:
                            try:
                                await self.experiment_git.create_experiment_branch(
                                    "loop2", "sft_training",
                                )
                                await self.experiment_git.commit_results(
                                    [checkpoint_path],
                                    f"Loop 2 SFT: {len(training_data)} examples",
                                )
                            except Exception:
                                logger.debug("Git commit failed (non-fatal)", exc_info=True)

                        # Return to serving phase (Ollama restart if needed)
                        await self.vram_scheduler.enter_serving_phase()

                        self._loop_status["loop2_distill"] = "monitoring"
                    else:
                        # Collect more traces if Loop 1 is running
                        await self._collect_traces_for_buffer()

                        # Persist buffer to disk after each collection round
                        if self._pending_buffer.size() > 0:
                            self._pending_buffer.save()
                            logger.debug(
                                "Buffer saved: %d examples", self._pending_buffer.size()
                            )

                except Exception:
                    logger.exception("Loop 2 error")
                    self._loop_status["loop2_distill"] = "error"
                    await asyncio.sleep(60.0)
                    self._loop_status["loop2_distill"] = "monitoring"

                await asyncio.sleep(30.0)

        except asyncio.CancelledError:
            pass
        finally:
            self._loop_status["loop2_distill"] = "stopped"
            logger.info("Loop 2 (distillation) stopped")

    @staticmethod
    def _free_training_vram() -> None:
        """Release all PyTorch GPU memory so Ollama can reclaim VRAM."""
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                free_mb = torch.cuda.mem_get_info()[0] / 1024 / 1024
                logger.info("GPU memory freed before serving: %.0f MiB available", free_mb)
        except Exception as e:
            logger.warning("Failed to free GPU memory: %s", e)

    async def _codex_diagnose(self, context: str) -> None:
        """Fire-and-forget: ask Codex to diagnose a pipeline failure."""
        if self._codex is None:
            return
        try:
            log_path = None
            logs_dir = Path(self.config.data_dir) / "logs"
            if logs_dir.exists():
                logs = sorted(logs_dir.glob("run_*.log"), key=lambda p: p.stat().st_mtime)
                if logs:
                    log_path = str(logs[-1])
            job_id = await self._codex.diagnose(
                context, log_path=log_path, background=True,
            )
            if job_id:
                logger.info("Codex diagnosis spawned: %s", job_id)
        except Exception:
            logger.debug("Codex diagnosis failed (non-fatal)", exc_info=True)

    async def _codex_review_training_data(self) -> None:
        """Request Codex review of pending training data (fire-and-forget)."""
        if self._codex is None or not self.config.codex.enabled:
            return
        if not self.config.codex.training_data_review:
            return
        try:
            sample = self._pending_buffer.sample(self.config.codex.training_review_sample_size)
            if not sample:
                return
            stats = self._pending_buffer.get_stats()
            trace_ctx = ""
            if self._trace_store:
                trace_ctx = self._trace_store.get_failure_summary(last_n_gens=3)
            job_id = await self._codex.review_training_data(sample, stats, trace_context=trace_ctx)
            if job_id:
                logger.info("Codex training data review spawned: %s", job_id)
        except Exception:
            logger.debug("Codex training data review failed (non-fatal)", exc_info=True)

    async def _check_stagnation_and_generate_curriculum(self) -> None:
        """If frontier hasn't improved, ask Codex to generate curriculum tasks."""
        if self._codex is None or self.curriculum is None:
            return
        if not self.config.codex.enabled or not self.config.codex.curriculum_generation:
            return

        # Get current best score
        current_best = 0.0
        if self._best_genome and hasattr(self._best_genome, "scores") and self._best_genome.scores:
            current_best = self._best_genome.scores.get("success_rate", 0.0)

        if abs(current_best - self._last_best_score) < 0.01:
            self._stagnation_count += 1
        else:
            self._stagnation_count = 0
        self._last_best_score = current_best

        if self._stagnation_count >= self.config.codex.curriculum_stagnation_gens:
            try:
                profile = self.curriculum.get_capability_profile()
                trace_ctx = ""
                if self._trace_store:
                    trace_ctx = self._trace_store.get_failure_summary(last_n_gens=5)
                job_id = await self._codex.generate_curriculum(
                    profile,
                    {},  # failure patterns from trace store
                    trace_context=trace_ctx,
                    n_tasks=self.config.codex.curriculum_batch_size,
                )
                if job_id:
                    logger.info(
                        "Codex curriculum generation spawned (stagnation=%d): %s",
                        self._stagnation_count, job_id,
                    )
                    self._stagnation_count = 0  # Reset after trigger
            except Exception:
                logger.debug("Codex curriculum generation failed (non-fatal)", exc_info=True)

    async def _collect_traces_for_buffer(self) -> None:
        """Collect rollout traces and feed corrected versions into the buffer."""
        assert self._trace_collector is not None
        assert self._trace_surgeon is not None
        assert self._pending_buffer is not None
        assert self.vllm_server is not None
        assert self.arena_manager is not None
        assert self.teacher_client is not None

        if self._best_genome is None:
            return

        # Sample tasks from curriculum
        if self.curriculum is None:
            return
        tasks = self.curriculum.sample_tasks(batch_size=5)
        if not tasks:
            return

        # Collect rollouts
        trajectories = await self._trace_collector.collect_rollouts(
            tasks=tasks,
            n_per_task=1,
            vllm_server=self.vllm_server,
            arena_manager=self.arena_manager,
            genome=self._best_genome,
        )

        # Single pass: count and collect failed trajectories
        failed = [t for t in trajectories if not t.success]
        logger.info(
            "Trace collection: %d trajectories (%d success, %d failed)",
            len(trajectories), len(trajectories) - len(failed), len(failed),
        )

        # Process failed trajectories: SDPO first (free), teacher fallback when needed
        for traj in failed:
                # SDPO: self-distillation using Qwen's own re-evaluation
                pairs: list = []
                if self._sdpo_reevaluator is not None and self._best_genome is not None:
                    try:
                        pairs = await self._sdpo_reevaluator.reevaluate(
                            traj, self.vllm_server, self._best_genome,
                        )
                        if pairs:
                            examples = self._sdpo_reevaluator.generate_training_examples(
                                pairs, traj,
                            )
                            for ex in examples:
                                self._pending_buffer.add(
                                    example=ex["example"],
                                    metadata=ex["metadata"],
                                )
                            logger.info(
                                "SDPO: %d contrastive pairs from trajectory %s (buffer=%d)",
                                len(pairs),
                                traj.trajectory_id[:12],
                                self._pending_buffer.size(),
                            )
                            # Track in wandb
                            avg_div = sum(p.weight for p in pairs) / len(pairs) if pairs else 0
                            wandb_tracker.log_sdpo(
                                trajectory_id=traj.trajectory_id,
                                num_pairs=len(pairs),
                                num_steps_checked=len(pairs),
                                avg_divergence=avg_div,
                                escalated_to_teacher=False,
                            )
                    except Exception:
                        logger.exception("SDPO re-evaluation failed")

                # Teacher fallback: only if SDPO produced nothing
                if not pairs:
                    try:
                        analysis = await self.teacher_client.correct_trace(traj)
                        if analysis and analysis.corrected_steps:
                            ex = self._trace_surgeon.generate_training_example(
                                traj, analysis,
                            )
                            if ex:
                                task_type = (
                                    traj.task.task_type.value
                                    if traj.task
                                    else "unknown"
                                )
                                self._pending_buffer.add(
                                    example=ex,
                                    metadata={
                                        "task_type": task_type,
                                        "failure_mode": "teacher_corrected",
                                        "source": self.config.teacher.provider,
                                        "difficulty": traj.task.difficulty if traj.task else 0.5,
                                    },
                                )
                                logger.info(
                                    "Teacher: corrected trajectory %s (%d steps)",
                                    traj.trajectory_id[:12],
                                    len(analysis.corrected_steps),
                                )
                    except Exception:
                        logger.exception("Teacher trace surgery failed")

    # ------------------------------------------------------------------
    # Loop 3: Overnight RL
    # ------------------------------------------------------------------

    async def _run_loop3(self) -> None:
        """Start RL training during the overnight window."""
        assert self._rl_runner is not None
        assert self.vram_scheduler is not None
        self._loop_status["loop3_rl"] = "waiting"
        logger.info("Loop 3 (RL) started — waiting for overnight window")

        # Wait for Loop 1 to finish initial population + at least one GEPA cycle
        # before stealing the GPU for RL training
        logger.info("Loop 3: waiting 5 minutes for Loop 1/2 to collect initial data...")
        await asyncio.sleep(300)

        try:
            while not self._shutdown_event.is_set():
                try:
                    if self._is_overnight_window():
                        try:
                            require_autonomous_rl_enabled(self.config)
                        except SafetyGateError as exc:
                            logger.error("Loop 3 RL blocked by safety gate: %s", exc)
                            self._loop_status["loop3_rl"] = "blocked_by_safety_gate"
                            await asyncio.sleep(600)
                            continue

                        # Wait for Loop 2 to finish if it's training
                        if self._loop_status.get("loop2_distill") == "training":
                            logger.info("Loop 3: waiting for Loop 2 SFT to finish...")
                            await asyncio.sleep(60)
                            continue
                        logger.info("Loop 3: overnight window — starting RL")
                        self._loop_status["loop3_rl"] = "training"

                        result = await self._rl_runner.run_overnight(
                            config=self.config.loop3,
                            vram_scheduler=self.vram_scheduler,
                            vllm_server=self.vllm_server,
                            arena_manager=self.arena_manager,
                            teacher_client=self.teacher_client,
                            curriculum_engine=self.curriculum,
                            genome=self._best_genome,
                        )

                        self._metrics["loop3"] = result
                        logger.info("Loop 3: RL training complete: %s", result)

                        # Tag the best checkpoint
                        if self.experiment_git and result.get("improved"):
                            try:
                                require_checkpoint_promotion_enabled(self.config)
                            except SafetyGateError as exc:
                                logger.error(
                                    "Loop 3: best-checkpoint tag blocked by safety gate: %s",
                                    exc,
                                )
                            else:
                                await self.experiment_git.tag_best(
                                    f"best-rl-{time.strftime('%Y%m%d')}"
                                )

                        self._loop_status["loop3_rl"] = "waiting"

                        # Sleep until the next overnight window
                        await asyncio.sleep(3600)
                    else:
                        await asyncio.sleep(300)

                except Exception:
                    logger.exception("Loop 3 error")
                    self._loop_status["loop3_rl"] = "error"
                    await self._codex_diagnose(
                        "Loop 3 RL training crashed. Check the latest log for the traceback. "
                        "Diagnose root cause and suggest whether to retry or skip this cycle."
                    )
                    await asyncio.sleep(600)
                    self._loop_status["loop3_rl"] = "waiting"

        except asyncio.CancelledError:
            pass
        finally:
            self._loop_status["loop3_rl"] = "stopped"
            logger.info("Loop 3 (RL) stopped")

    def _is_overnight_window(self) -> bool:
        """Check whether the current time falls in the overnight training window."""
        hour = datetime.now().hour
        start = self.config.schedule.loop3_start_hour
        end = self.config.schedule.loop3_end_hour

        if start > end:
            # Window wraps midnight (e.g. 22:00 - 06:00)
            return hour >= start or hour < end
        return start <= hour < end

    # ------------------------------------------------------------------
    # Periodic evaluation
    # ------------------------------------------------------------------

    async def _run_eval(self) -> None:
        """Run periodic evaluation against benchmark tasks."""
        assert self.eval_harness is not None
        self._loop_status["eval"] = "idle"
        logger.info("Periodic evaluation started")

        frequency_seconds = self.config.schedule.eval_frequency_minutes * 60
        data_dir = Path(self.config.data_dir)
        results_dir = data_dir / "eval_results"
        results_dir.mkdir(parents=True, exist_ok=True)

        previous_result: EvalResult | None = None
        previous_benchmark_path: Path | None = None

        try:
            while not self._shutdown_event.is_set():
                await asyncio.sleep(frequency_seconds)

                if self._shutdown_event.is_set():
                    break

                try:
                    self._loop_status["eval"] = "running"
                    benchmark_path, benchmark_source = self._resolve_benchmark_path()
                    if benchmark_path is None:
                        logger.warning(
                            "Periodic evaluation skipped: no benchmark tasks available"
                        )
                        self._loop_status["eval"] = "idle"
                        continue

                    if previous_benchmark_path != benchmark_path:
                        logger.info(
                            "Periodic evaluation source: %s (%s)",
                            benchmark_source,
                            benchmark_path,
                        )
                        previous_result = None
                        previous_benchmark_path = benchmark_path

                    tasks = self.eval_harness.load_benchmark_tasks(str(benchmark_path))
                    if benchmark_source == "seed_holdout_fallback":
                        _, tasks = self._split_seed_holdout(tasks)
                    if not tasks or self._best_genome is None:
                        self._loop_status["eval"] = "idle"
                        continue

                    result = await self.eval_harness.run_evaluation(
                        tasks=tasks,
                        vllm_server=self.vllm_server,
                        arena_manager=self.arena_manager,
                        genome=self._best_genome,
                    )

                    # Save results
                    result_path = str(
                        results_dir / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
                    )
                    self.eval_harness.save_results(result, result_path)
                    self._metrics["latest_eval"] = {
                        **result.score_vector,
                        "benchmark_path": str(benchmark_path),
                        "benchmark_source": benchmark_source,
                    }

                    # Regression check
                    if previous_result is not None:
                        passed, details = self.eval_harness.run_regression_check(
                            before=previous_result,
                            after=result,
                        )
                        if not passed:
                            logger.warning(
                                "Regression detected: %s", details
                            )
                            self._metrics["regression"] = details
                            await self._codex_diagnose(
                                f"Eval regression detected. Details: {details}. "
                                f"Investigate what changed between training cycles and "
                                f"whether the latest adapter should be rolled back."
                            )
                        else:
                            logger.info("Eval passed regression check")

                    previous_result = result
                    self._loop_status["eval"] = "idle"

                except Exception:
                    logger.exception("Periodic evaluation error")
                    self._loop_status["eval"] = "error"

        except asyncio.CancelledError:
            pass
        finally:
            self._loop_status["eval"] = "stopped"
            logger.info("Periodic evaluation stopped")

    def _refresh_best_genome_from_loop1(self) -> None:
        """Refresh the cached best genome from Loop 1 state."""
        updated = self._select_best_genome()
        if updated is None:
            return

        changed = (
            self._best_genome is None
            or updated.genome_id != self._best_genome.genome_id
            or updated.scores != self._best_genome.scores
        )
        self._best_genome = updated
        if changed:
            logger.info(
                "Best genome refreshed from Loop 1: genome=%s success_rate=%.4f",
                updated.genome_id,
                updated.scores.get("success_rate", 0.0),
            )

    def _select_best_genome(self) -> PromptGenome | None:
        """Select the best available genome from Loop 1 runtime or disk state."""
        candidates: list[PromptGenome] = []

        if self._gepa_engine is not None:
            population = getattr(self._gepa_engine, "population", None)
            if isinstance(population, list):
                candidates.extend(
                    g for g in population if isinstance(g, PromptGenome)
                )

        if not candidates:
            pop_path = Path(self.config.data_dir) / "loop1_gepa" / "population.json"
            if pop_path.exists():
                try:
                    candidates.extend(load_population(pop_path))
                except Exception:
                    logger.debug("Failed to reload Loop 1 population from disk", exc_info=True)

        if not candidates:
            return None

        return max(candidates, key=lambda g: g.scores.get("success_rate", 0.0))

    def _resolve_benchmark_path(self) -> tuple[Path | None, str]:
        """Resolve the best available benchmark file for periodic evaluation."""
        data_dir = Path(self.config.data_dir)

        benchmark_roots = [
            data_dir / "benchmarks",
            Path("eval/benchmarks"),
        ]
        for root in benchmark_roots:
            benchmark_file = self._find_task_file(root, allow_seed=False)
            if benchmark_file is not None:
                return benchmark_file, "benchmark"

        seed_tasks = data_dir / "curriculum" / "seed_tasks.json"
        if seed_tasks.exists():
            return seed_tasks, "seed_holdout_fallback"

        return None, "missing"

    def _split_seed_holdout(
        self,
        tasks: list[TaskSpec],
        eval_fraction: float = 0.2,
    ) -> tuple[list[TaskSpec], list[TaskSpec]]:
        """Split seed tasks into deterministic train/eval subsets."""
        if len(tasks) <= 1:
            return tasks, tasks

        ordered = sorted(tasks, key=self._task_sort_key)
        eval_count = max(1, int(round(len(ordered) * eval_fraction)))
        eval_count = min(eval_count, len(ordered) - 1)
        eval_tasks = ordered[-eval_count:]
        eval_ids = {task.task_id for task in eval_tasks if task.task_id}
        train_tasks = [
            task for task in ordered if task.task_id not in eval_ids
        ]

        if not train_tasks:
            train_tasks = ordered[:-1]
            eval_tasks = ordered[-1:]

        return train_tasks, eval_tasks

    @staticmethod
    def _task_sort_key(task: TaskSpec) -> str:
        """Stable ordering key for deterministic task splits."""
        raw = task.task_id or task.description
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _find_task_file(root: Path, *, allow_seed: bool) -> Path | None:
        """Find a task file under a directory or validate a file path."""
        if root.is_file():
            if allow_seed:
                return root
            return None if "seed" in root.stem.lower() else root

        if not root.is_dir():
            return None

        candidates: list[Path] = []
        for pattern in ("*.json", "*.jsonl"):
            candidates.extend(p for p in root.rglob(pattern) if p.is_file())

        if not allow_seed:
            candidates = [p for p in candidates if "seed" not in p.stem.lower()]

        if not candidates:
            return None

        return sorted(
            candidates,
            key=lambda p: (-p.stat().st_mtime, p.name.lower()),
        )[0]

    # ------------------------------------------------------------------
    # Status reporting
    # ------------------------------------------------------------------

    async def _run_status_reporter(self) -> None:
        """Periodically log system status."""
        try:
            while not self._shutdown_event.is_set():
                await asyncio.sleep(120)
                self._report_status()
        except asyncio.CancelledError:
            pass

    def _report_status(self) -> None:
        """Log the current status of all loops."""
        uptime = time.time() - self._start_time if self._start_time else 0
        budget_summary = (
            self.budget_tracker.get_summary() if self.budget_tracker else {}
        )

        hourly_usd = budget_summary.get("hourly_usd", 0)
        daily_usd = budget_summary.get("daily_usd", 0)

        logger.info(
            "=== MasterLoop Status (uptime %.0fs) ===\n"
            "  Loops: %s\n"
            "  Budget: $%.2f hourly / $%.2f daily\n"
            "  Metrics: %s",
            uptime,
            self._loop_status,
            hourly_usd,
            daily_usd,
            {k: v for k, v in self._metrics.items() if k != "loop1"},
        )

        # Track in wandb
        wandb_tracker.log_budget(
            hourly_usd=hourly_usd,
            daily_usd=daily_usd,
            teacher_calls=budget_summary.get("num_calls", 0),
        )
        wandb_tracker.log_pipeline_status(
            uptime_seconds=uptime,
            loop1_status=self._loop_status.get("loop1_gepa", "unknown"),
            loop2_status=self._loop_status.get("loop2_distill", "unknown"),
            loop3_status=self._loop_status.get("loop3_rl", "unknown"),
        )

    def get_status(self) -> dict[str, Any]:
        """Return a snapshot of the current system status."""
        return {
            "uptime_seconds": time.time() - self._start_time if self._start_time else 0,
            "loops": dict(self._loop_status),
            "metrics": dict(self._metrics),
            "budget": self.budget_tracker.get_summary() if self.budget_tracker else {},
        }

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _signal_handler(self) -> None:
        """Handle SIGINT/SIGTERM for graceful shutdown."""
        logger.info("Shutdown signal received")
        self._shutdown_event.set()
        for task in self._tasks:
            task.cancel()

    async def _shutdown(self) -> None:
        """Clean up all subsystems."""
        logger.info("MasterLoop shutting down...")

        # Cancel any remaining tasks
        for task in self._tasks:
            if not task.done():
                task.cancel()

        # Wait for tasks to finish
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        # Stop local LLM server
        if self.vllm_server:
            await self.vllm_server.stop()

        logger.info("MasterLoop shutdown complete")
