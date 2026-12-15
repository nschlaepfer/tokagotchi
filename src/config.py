"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    # Ollama model for inference (Loop 1 rollouts, arena episodes)
    name: str = "qwen3.8:27b"
    # Base Ollama model used when merging LoRA adapters back into GGUF.
    # This stays stable even after the serving model switches to tokagotchi:latest.
    base_ollama_model: str = "qwen3.8:27b"
    quantization: str = "q4_k_m"  # Ollama handles quantization internally
    ollama_port: int = 11434
    ollama_host: str = "localhost"
    ollama_num_ctx: int = 2048
    # HuggingFace model for training (Loop 2 SFT, Loop 3 RL)
    hf_model_path: str = "models/Qwen3.8-27B"
    # Same local path kept for compatibility with earlier config references.
    hf_model_path_27b: str = "models/Qwen3.8-27B"
    # Larger sparse coding model for later scale-up on machines with enough headroom.
    hf_model_path_35b_a3b: str = "models/Qwen3.6-35B-A3B"


@dataclass
class TeacherConfig:
    # Teacher model settings. Runtime default is Codex; set provider="claude"
    # to route teacher calls through Claude Code instead.
    provider: str = "codex"
    daily_budget_usd: float = 50.0
    hourly_budget_usd: float = 10.0
    # Path kept from the Opus-era name so existing session logs stay in place.
    session_dir: str = "./data/opus_sessions"
    model: str = "gpt-6.2-sol"
    model_reasoning_effort: str = "medium"
    default_max_turns: int = 10
    default_max_budget_per_call_usd: float = 0.50


@dataclass
class VRAMConfig:
    total_gb: int = 32
    serving_allocation_gb: int = 16
    training_allocation_gb: int = 32


@dataclass
class ScheduleConfig:
    loop1_continuous: bool = True
    loop2_trigger_threshold: int = 500
    loop2_diversity_min_types: int = 3
    loop3_start_hour: int = 22
    loop3_end_hour: int = 6
    eval_frequency_minutes: int = 60


@dataclass
class LoRAConfig:
    rank: int = 64
    alpha: int = 32
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    dropout: float = 0.05


@dataclass
class Loop1Config:
    population_size: int = 20
    experiments_per_hour: int = 50
    eval_tasks_per_genome: int = 10
    pareto_objectives: list[str] = field(default_factory=lambda: [
        "success_rate", "avg_steps", "tool_accuracy", "code_quality",
    ])
    mutation_temperature: float = 0.7
    crossover_rate: float = 0.2
    elite_size: int = 5
    max_prompt_length: int = 4000
    # DSPy GEPA integration
    use_dspy_gepa: bool = False  # matches config/loop1_gepa.yaml; needs the optional dspy extra
    dspy_num_threads: int = 4
    dspy_max_metric_calls: int = 150


@dataclass
class Loop2Config:
    teacher_ratio: float = 0.20
    mentor_ratio: float = 0.80
    min_buffer_size: int = 10
    max_buffer_size: int = 5000
    diversity_min_task_types: int = 3
    diversity_min_failure_modes: int = 3
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    learning_rate: float = 2e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    max_steps: int = 500
    gradient_checkpointing: bool = True
    bf16: bool = True


@dataclass
class DAPOConfig:
    epsilon_low: float = 0.1
    epsilon_high: float = 0.28


@dataclass
class Loop3Config:
    algorithm: str = "grpo"
    tree_branching_factor: int = 4
    prefix_share_depth: int = 3
    rollout_temperature: float = 0.8
    rollout_top_p: float = 0.95
    dapo: DAPOConfig = field(default_factory=DAPOConfig)
    min_entropy: float = 0.01
    entropy_coeff: float = 0.01
    echo_trap_threshold: int = 3
    min_trajectory_reward: float = 0.1
    train_batch_size: int = 16
    rollout_n: int = 4
    learning_rate: float = 5e-7
    total_epochs: int = 3
    kl_loss_coef: float = 0.001
    gradient_checkpointing: bool = True
    bf16: bool = True


@dataclass
class ArenaConfig:
    docker_image: str = "qwen-arena:latest"
    memory_limit: str = "2g"
    cpu_limit: int = 2
    timeout_seconds: int = 60
    network: str = "none"
    max_tool_calls: int = 20
    warmup_containers: int = 4


@dataclass
class SafetyConfig:
    """Fail-closed gates for autonomous training and execution."""

    allow_unsafe_host_execution: bool = False
    enable_autonomous_sft: bool = False
    enable_autonomous_rl: bool = False
    enable_checkpoint_promotion: bool = False
    allow_teacher_generated_tests: bool = False
    gate_evidence_path: str = "./data/safety/truth_gate.json"


@dataclass
class RewardWeights:
    outcome: float = 0.6
    process: float = 0.3
    efficiency: float = 0.1


@dataclass
class CodexConfig:
    """Configuration for Codex (GPT-6.2 Sol) integration gates."""
    enabled: bool = True
    model: str = "gpt-6.2-sol"
    model_reasoning_effort: str = "medium"
    # Individual gate toggles
    training_data_review: bool = True
    curriculum_generation: bool = True
    failure_diagnostics: bool = True
    mutation_review: bool = True
    # Sampling parameters
    training_review_sample_size: int = 20
    curriculum_batch_size: int = 5
    curriculum_stagnation_gens: int = 5


@dataclass
class UsageFlywheelConfig:
    """Configuration for product-use trace collection and boosted supervision."""

    enabled: bool = True
    trace_dir: str = "./data/usage_traces"
    pending_jsonl: str = "./data/pending.jsonl"
    privacy_mode: str = "local-only"
    redact_secrets: bool = True
    codex_boost: str = "on_failure"  # never | on_failure | always
    codex_sandbox: str = "read-only"
    student_timeout_seconds: float = 120.0
    codex_timeout_seconds: float = 300.0
    max_student_tokens: int = 1024
    student_num_ctx: int = 2048


@dataclass
class SoftPromptConfig:
    """Soft-prompt distillation loop (CSPD, arXiv 2611.27376). Off by default."""

    enabled: bool = False
    # Pending-buffer metadata key that names a record's skill.
    skill_key: str = "task_type"
    # Skills to train; empty means every skill with enough examples.
    skills: list[str] = field(default_factory=list)
    num_virtual_tokens: int = 256
    # Use Loop 2 teacher-corrected traces that no verifier checked.
    include_unverified_teacher_traces: bool = False
    min_examples_per_skill: int = 32
    # Random context prefix F on about half of the training examples.
    prefix_fraction: float = 0.5
    prefix_min_tokens: int = 128
    prefix_max_tokens: int = 256
    optimizer: str = "muon"  # muon | adamw
    learning_rate: float = 0.03
    min_learning_rate: float = 0.003
    total_updates: int = 200
    global_batch_size: int = 64
    micro_batch_size: int = 1
    grad_clip: float = 1.0
    seed: int = 42
    load_in_4bit: bool = True
    gradient_checkpointing: bool = True
    # Training sequence limit, including the soft prompt itself.
    max_seq_length: int = 2048
    # Composed prompts may use at most this share of the student's num_ctx.
    max_context_fraction: float = 0.5
    output_dir: str = "./data/soft_prompts"


@dataclass
class MasterConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    vram: VRAMConfig = field(default_factory=VRAMConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    loop1: Loop1Config = field(default_factory=Loop1Config)
    loop2: Loop2Config = field(default_factory=Loop2Config)
    loop3: Loop3Config = field(default_factory=Loop3Config)
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    reward_weights: RewardWeights = field(default_factory=RewardWeights)
    codex: CodexConfig = field(default_factory=CodexConfig)
    usage_flywheel: UsageFlywheelConfig = field(default_factory=UsageFlywheelConfig)
    soft_prompt: SoftPromptConfig = field(default_factory=SoftPromptConfig)
    data_dir: str = "./data"

    @property
    def opus(self) -> TeacherConfig:
        """Deprecated alias for :attr:`teacher` (old configs used ``opus:``)."""
        return self.teacher


# Deprecated alias kept so older imports keep working.
OpusConfig = TeacherConfig


def _merge_dicts(base: dict, override: dict) -> dict:
    """Deep merge override into base."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _merge_dicts(result[k], v)
        else:
            result[k] = v
    return result


def _apply_dict(obj: Any, d: dict) -> None:
    """Recursively apply dict values to a dataclass."""
    for k, v in d.items():
        if hasattr(obj, k):
            attr = getattr(obj, k)
            if hasattr(attr, "__dataclass_fields__") and isinstance(v, dict):
                _apply_dict(attr, v)
            else:
                setattr(obj, k, v)


def load_config(config_dir: str | Path = "config") -> MasterConfig:
    """Load and merge all YAML configs into a MasterConfig."""
    config_dir = Path(config_dir)
    merged: dict = {}

    yaml_files = [
        "master.yaml", "loop1_gepa.yaml", "loop2_distill.yaml",
        "loop3_rl.yaml", "arena.yaml", "curriculum.yaml", "rewards.yaml",
        "soft_prompt.yaml",
    ]

    for fname in yaml_files:
        fpath = config_dir / fname
        if fpath.exists():
            with open(fpath) as f:
                data = yaml.safe_load(f) or {}
            merged = _merge_dicts(merged, data)

    cfg = MasterConfig()
    _apply_dict(cfg, merged)
    return cfg
