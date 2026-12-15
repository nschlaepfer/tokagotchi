# tokagotchi

**Raise your own AI on a single GPU.**

tokagotchi is a local self-improving AI system built around a product-use data flywheel. You use it on real tasks, the local Qwen3.8 27B student tries first, and Codex GPT-6.2 Sol can rescue failures through the Codex CLI harness. Those local traces become targeted supervision for the student over time.

Think of it as a Tamagotchi for LLMs: you feed it tasks, it learns from its mistakes, and it grows stronger overnight.

## How It Works

The product loop comes first:

1. The user gives tokagotchi a real local task.
2. The Qwen student attempts it through Ollama.
3. Tokagotchi records a local trace with task metadata, student output, status, and redaction info.
4. If the student fails or is unavailable, Codex GPT-6.2 Sol can complete or repair the task.
5. The trace stays unreviewed until the user accepts, rejects, edits, rates, or marks it private/sensitive.
6. Only accepted, non-private, useful traces can be promoted into the pending SFT buffer.
7. GEPA/OmniGEPA-style optimizers use the reviewed traces to improve prompts, harness settings, curriculum, and training filters.

See [docs/PRODUCT_FLYWHEEL.md](docs/PRODUCT_FLYWHEEL.md) for the detailed success criteria and OmniGEPA notes.

Safety status: autonomous SFT, RL, and checkpoint promotion are disabled by default until oracle-backed task validation and reproducible test evidence pass. See [docs/TRUTH_AND_SAFETY_GATES.md](docs/TRUTH_AND_SAFETY_GATES.md).

Docker proof status: the GitHub Actions Docker proof gate passes on `main`. Autonomous learning is still locked until a human reviews the generated truth-gate evidence and explicitly opts in. See [docs/DOCKER_PROOF.md](docs/DOCKER_PROOF.md).

Three training loops support that product flywheel:

### Loop 1 — Prompt Evolution (minutes)
GEPA-style evolutionary optimization of prompts and context. No weight updates — just finding the best way to talk to your model. The configured teacher model defaults to Codex GPT-6.2 Sol, which analyzes execution traces, diagnoses failures, and proposes targeted mutations. **Forced mutation diversity** cycles through 5 high-impact types (add_example, modify_tool_instructions, strengthen_instruction, add_error_recovery, add_cot_step) to prevent defaulting to shallow rephrasing. Based on [Training-Free GRPO](https://arxiv.org/abs/2503.04644) and [GEPA](https://arxiv.org/abs/2502.02968).

### Loop 2 — On-Policy Distillation + SDPO (hours)
**Two-tier training signal generation from failed trajectories:**

1. **SDPO (free)**: Self-Distillation via Behavioral Divergence. After a failed episode, replays the trajectory through Qwen with error feedback injected. Steps where the model changes its action become contrastive training pairs — at zero API cost. See our paper on [Divergence-Gated Hierarchical Distillation](#research).

2. **Teacher trace surgery (fallback)**: When SDPO produces zero contrastive pairs (the model is "confidently wrong" even after seeing the error), the configured teacher performs targeted correction. The default teacher is Codex GPT-6.2 Sol; Claude Opus remains optional.

Corrections accumulate into a diversity-aware training buffer, then **LoRA fine-tuning via Unsloth** bakes the lessons into weights. Based on [SCoRe](https://arxiv.org/abs/2504.01408), [SDPO](https://arxiv.org/abs/2601.20802), and [OPSD](https://arxiv.org/abs/2601.18734).

### Soft-prompt distillation (optional, off by default)
A lighter alternative to LoRA for teaching skills. The student's weights stay frozen; each skill gets its own **soft prompt**, 256 trainable input vectors placed in the system message, learned from verifier-accepted teacher traces in the pending buffer (TaskJudge-passed or user-accepted flywheel traces; Loop 2's unchecked teacher corrections only if you opt in). About half the training examples get a random 128–256-token context prefix so a prompt still works when other context sits in front of it, and prompts for several skills are **concatenated at inference**. Based on [Composable Soft Prompt Distillation (CSPD)](https://arxiv.org/abs/2611.27376).

Two practical limits:

- **Context cost.** Every prompt you compose takes its length out of the student's context. With `num_ctx` 2048, four 256-vector prompts use half the window. `plan` and `compose` check this against `soft_prompt.max_context_fraction`.
- **Serving.** Ollama can't take soft prompts. Using them needs a Hugging Face `inputs_embeds` path (`compose_inputs_embeds` in `src/soft_prompt/trainer.py`); the loop is not wired into `master_loop` yet.

```bash
python scripts/run_soft_prompt_loop.py plan                         # CPU: usable traces per skill
python scripts/run_soft_prompt_loop.py compose code_debugging api_orchestration  # CPU: context check
python scripts/run_soft_prompt_loop.py train --skill code_debugging  # GPU; needs soft_prompt.enabled + the autonomous-SFT gate
```

The implementation follows the paper's text and is written from scratch. The paper's reference code ([UCSB-AI/CSPD](https://github.com/UCSB-AI/CSPD)) is CC BY-NC 4.0 and is not included here.

### Loop 3 — Reinforcement Learning (overnight)
Tree-GRPO with shared prefix rollouts for 4x efficiency. DAPO's asymmetric clipping prevents entropy collapse. RAGEN's trajectory filtering catches echo traps. Quantization noise from fitting on 32GB actually helps exploration. Based on [Tree-GRPO](https://arxiv.org/abs/2504.07641), [QeRL](https://arxiv.org/abs/2502.15405), [DAPO](https://arxiv.org/abs/2503.14476), and [RAGEN](https://arxiv.org/abs/2504.11723).

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  Product Use                                        │
│  scripts/run_usage_flywheel.py + review_usage_trace │
└──────────┬────────────────┬───────────────┬─────────┘
           │                │               │
    ┌──────▼──────┐  ┌──────▼──────┐  ┌────▼────────┐
    │ Local Trace │  │ Qwen        │  │ Codex Boost │
    │ Store       │  │ Student     │  │ on Failure  │
    └──────┬──────┘  └──────┬──────┘  └────┬────────┘
           │                │               │
    ┌──────▼────────────────▼───────────────▼─────────┐
    │ User Feedback Gate (accept/reject/edit/rate)     │
    └──────────────────────┬──────────────────────────┘
                           │ accepted only
    ┌──────────────────────▼──────────────────────────┐
    │ Pending SFT Buffer (real user task supervision)  │
    └──────────────────────┬──────────────────────────┘
                           │
    ┌──────▼──────┐  ┌──────▼──────┐  ┌────▼────────┐
    │  Loop 1     │  │  Loop 2     │  │  Loop 3     │
    │  Prompt     │  │  SDPO +     │  │  Tree-GRPO  │
    │  Evolution  │  │  Unsloth    │  │  RL         │
    └──────┬──────┘  └──────┬──────┘  └────┬────────┘
           │                │               │
    ┌──────▼────────────────▼───────────────▼─────────┐
    │  Qwen3.8 27B (think=true) — RTX 5090 32GB        │
    │  Ollama serving / Unsloth LoRA training          │
    └──────────────────────┬──────────────────────────┘
                           │
    ┌──────────────────────▼──────────────────────────┐
    │  Agent Arena (Docker fail-closed by default)     │
    │  bash, python, files, SQL, APIs                  │
    │  Self-Evolving Curriculum + 3-tier rewards       │
    └─────────────────────────────────────────────────┘
```

## Key Technical Details

- **Training via Unsloth**: Qwen3.8 is built on the Qwen3.5-family architecture. The supported Windows path is [Unsloth](https://unsloth.ai) rather than raw bitsandbytes 4-bit loading. See `docs/KNOWN_ISSUES.md` for details.
- **Thinking mode**: Qwen thinking models should run with `think=true` in this harness. The system handles reasoning/thinking fields natively.
- **Action parser**: Robust multi-format parser handles Qwen's output patterns including `<think>` blocks, orphaned `</think>` tags, bracket-style `[action content]`, and reasoning text before actions.
- **Subscription auth**: Default teacher calls route through `codex exec`, so normal Codex subscription login is used instead of project-level API keys. If you opt into Claude, calls route through `claude -p`.
- **Product-use traces**: Real-use traces are written locally under `data/usage_traces/`, redacted for common secret patterns, ignored by Git, and blocked from training until accepted through feedback controls.
- **Sandbox backend**: Arena loops require Docker by default and fail closed if Docker is unavailable. Host subprocess execution is dev-only and requires `--unsafe-host-code-execution`.
- **Docker proof gate**: `scripts/prove_docker_gate.py` builds the arena image, builds a clean proof image, runs task-bank validation through Docker, runs the integration suite, and writes reviewable JSON evidence under `data/proofs/`.
- **Canonical judge**: `TaskJudge` is the single success authority. A `submit` action is not success unless the task oracle passes.
- **Mutation lineage**: Every genome stores its mutation type, teacher diagnosis, rationale, and creation timestamp. Full mutation history logs to `mutation_log.jsonl`.
- **Trajectory persistence**: Eval results save full step-by-step data (actions, observations, reasoning, rewards) for replay and analysis.
- **Weights & Biases**: Real-time tracking of genome evals, SDPO pairs, training loss, budget, and pipeline status at [wandb.ai](https://wandb.ai).

## Model Defaults

Verified on 2026-07-27:

| Role | Default | Why |
|------|---------|-----|
| Student / local serving | `qwen3.8:27b` | Newest open Qwen dense 27B model (18GB at Ollama's default 4-bit quant, Unsloth QLoRA support). The `num_ctx=2048` cap was smoke-tested on the earlier `qwen3.6:27b` on this 32GB RTX 5090; re-run `scripts/smoke_test.py` after pulling 3.8 and avoid large contexts until then. See [Ollama qwen3.8](https://ollama.com/library/qwen3.8), [Qwen3.8-27B on Hugging Face](https://huggingface.co/Qwen/Qwen3.8-27B) and [Unsloth's Qwen3.8 guide](https://unsloth.ai/docs/models/qwen3.8/train). |
| Teacher / judge / reviewer | `gpt-6.2-sol` with `medium` effort | Default Codex teacher path through `codex exec`, using the user's Codex subscription auth. Codex retired GPT-5.6 Sol on 2026-12-02 and maps it to GPT-6.2 Sol ([Codex models](https://learn.chatgpt.com/docs/models)); `gpt-6.3-astra` is an option for harder work if your account offers it. See the [OpenAI Codex CLI docs](https://learn.chatgpt.com/docs/codex/cli) and [Codex repository](https://github.com/openai/codex). |
| Optional Claude provider | `opus` with `high` effort | Kept for users with Claude Code access. `opus` is Claude Code's alias for the newest Opus model, so it stays current; pass a full model name to pin a version. To use it, set `teacher.provider: "claude"`, `teacher.model: "opus"`, and `teacher.model_reasoning_effort: "high"` in `config/master.yaml`. See [Claude models](https://platform.claude.com/docs/en/about-claude/models/overview) and [Claude Code model settings](https://code.claude.com/docs/en/model-config). |

## Requirements

- **GPU**: NVIDIA RTX 5090 (32GB) or similar
- **OS**: Windows 11 (Git Bash / MSYS2)
- **Docker**: Required for default arena loops. Host subprocess mode is available only with an explicit unsafe dev flag.
- **CLI**: Codex CLI logged into your ChatGPT/Codex subscription. Claude Code CLI is optional and only needed if you switch `teacher.provider` to `claude`.
- **Python**: 3.11+
- **Model**: Pulled via Ollama (`ollama pull qwen3.8:27b`). The default config caps local student calls at `num_ctx=2048` for 32GB VRAM stability.
- **Training**: `pip install unsloth triton-windows`; for LoRA training, download `Qwen/Qwen3.8-27B` to `models/Qwen3.8-27B`
- **Storage**: ~25GB for Ollama-only use; ~80GB+ if keeping Hugging Face weights and checkpoints for training

## Quick Start

```bash
# Clone and setup
git clone https://github.com/nschlaepfer/tokagotchi.git
cd tokagotchi
pip install -e .
pip install unsloth triton-windows

# Login/check CLIs
codex login
codex --version

# Pull the local student model
ollama pull qwen3.8:27b

# WSL + Windows Ollama note:
# if localhost does not resolve from WSL, tokagotchi also tries the WSL gateway automatically.

# Download HF weights for Loop 2 / Loop 3 training
huggingface-cli download Qwen/Qwen3.8-27B --local-dir models/Qwen3.8-27B

# Run the full self-improving pipeline
python scripts/run_all.py --config config/ --log-file data/logs/run.log --log-level INFO

# Run one product-use flywheel task
python scripts/run_usage_flywheel.py "Explain why the latest test failed and propose a fix."

# Review and promote a useful trace
python scripts/review_usage_trace.py list
python scripts/review_usage_trace.py accept TRACE_ID --rating 5 --promote

# Dry-run trace collection without Ollama or Codex calls
python scripts/run_usage_flywheel.py "Check flywheel wiring." --dry-run

# Check local dogfood readiness and safety-gate state
python scripts/tokagotchi_doctor.py --check-ollama

# Container/CI readiness check without .git, user-local Codex, or Docker probes
python scripts/tokagotchi_doctor.py --skip-git --skip-codex --skip-docker

# Validate tasks before optimization
python scripts/validate_task_bank.py data/curriculum/seed_tasks.json --static-only

# Dry-run the Docker proof command plan
python scripts/prove_docker_gate.py --dry-run

# Run the real Docker proof on a machine where Docker works
python scripts/prove_docker_gate.py

# WSL fallback if Docker Desktop is running and a Unix Docker socket is available
python scripts/prove_docker_gate.py --docker-bin "/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe"

# Or run just Loop 1 (prompt evolution, cheapest; requires Docker by default)
python scripts/run_loop1.py --iterations 10
```

## Project Structure

```
tokagotchi/
├── config/              # YAML configs for all loops, arena, rewards
├── src/
│   ├── orchestrator/    # Teacher client, budget tracker, master loop, git experiments
│   ├── loop1_gepa/      # Prompt evolution: genome, mutations, Pareto frontier
│   ├── loop2_distill/   # SDPO + Unsloth SFT: trace surgery, training, mentor sessions
│   ├── loop3_rl/        # RL: Tree-GRPO, DAPO clipping, trajectory filtering
│   ├── soft_prompt/     # Optional CSPD soft-prompt distillation (frozen student)
│   ├── arena/           # Docker/explicit-dev sandboxes + tools (bash, python, SQL, APIs)
│   ├── curriculum/      # Self-Evolving Curriculum, task generation, frontier probing
│   ├── usage_flywheel/  # Real-use traces, redaction, Codex boost, feedback controls
│   ├── rewards/         # Outcome, process (teacher-judged), efficiency, composite
│   └── infra/           # Ollama server, VRAM scheduler, eval harness, wandb tracker
├── paper/               # DGHD paper (LaTeX)
├── docs/                # Reference papers (PDFs) + KNOWN_ISSUES.md
├── data/                # Seed prompts, seed tasks, generated data, checkpoints
├── scripts/             # CLI entry points + setup
└── eval/                # Benchmarks + regression suite
```

## Proof Gates

Use this order:

1. Local checks while developing:

   ```bash
   python -m compileall -q src scripts
   python scripts/test_all_loops.py --json-out /tmp/tokagotchi-tests.json
   python scripts/validate_task_bank.py data/curriculum/seed_tasks.json --static-only --summary
   python scripts/validate_task_bank.py data/curriculum/seed_tasks.json --unsafe-host-code-execution --command-timeout-seconds 5 --summary
   python scripts/tokagotchi_doctor.py --json-out /tmp/tokagotchi-doctor.json
   ```

2. Docker proof before unlocking autonomous learning:

   ```bash
   python scripts/prove_docker_gate.py
   ```

   If you are in WSL and Docker Desktop is running with a mountable Unix Docker socket:

   ```bash
   python scripts/prove_docker_gate.py --docker-bin "/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe"
   ```

3. Human review of `data/proofs/docker_gate/<timestamp>/truth_gate_candidate.json`.

Do not enable autonomous SFT, RL, or checkpoint promotion from host-only proof.

If local Docker Desktop is unavailable, use the `Docker Proof Gate` GitHub Actions workflow. It runs the same proof runner on an Ubuntu runner and uploads the proof artifacts for review.

## Research

This project introduces **Divergence-Gated Hierarchical Distillation (DGHD)** — a novel training framework that uses behavioral divergence as a gating mechanism to route failed trajectories between free self-distillation and costly expert supervision. The core insight: when a model doesn't change its behavior after seeing error feedback, it's in a blind spot that only an external teacher can fix. See `paper/main.tex` for the full writeup.

### Key Papers

| Paper | What we use |
|-------|------------|
| [SDPO](https://arxiv.org/abs/2601.20802) (2026) | Self-distillation from feedback; 6x faster than GRPO |
| [OPSD](https://arxiv.org/abs/2601.18734) (2026) | On-policy self-distillation; 10-100x cheaper than RL |
| [QeRL](https://arxiv.org/abs/2502.15405) (ICLR 2026) | Quantized RL on single GPU; noise helps exploration |
| [RAGEN](https://arxiv.org/abs/2504.11723) | StarPO framework; echo trap prevention |
| [Tree-GRPO](https://arxiv.org/abs/2504.07641) (ICLR 2026) | 4x rollout efficiency via shared prefixes |
| [DAPO](https://arxiv.org/abs/2503.14476) | Clip-Higher fixes for GRPO entropy collapse |
| [GEPA](https://arxiv.org/abs/2502.02968) (ICLR 2026) | Evolutionary prompt optimization |
| [SCoRe](https://arxiv.org/abs/2504.01408) | Student-explores, teacher-corrects distillation |
| [Training-Free GRPO](https://arxiv.org/abs/2503.04644) | Context-space optimization beats weight updates |
| [WEBRL](https://arxiv.org/abs/2411.02337) (ICLR 2025) | Self-evolving curriculum; 9x improvement |
| [HCAPO](https://arxiv.org/abs/2603.08754) (2026) | Hindsight credit assignment for long-horizon agents |
| [CSPD](https://arxiv.org/abs/2611.27376) (2026) | Composable per-skill soft prompts distilled onto a frozen student |

## Cost Estimates

| Component | Rate | Daily Estimate |
|-----------|------|---------------|
| Loop 1 mutations | Codex subscription / provider-limited | tracked for observability |
| Loop 2 SDPO (local) | $0 | $0 |
| Loop 2 teacher fallback | Codex subscription / provider-limited | tracked for observability |
| Optional Claude mode | Claude Code subscription / provider-limited | only used if `teacher.provider: "claude"` |
| Loop 2 training (local, Unsloth) | $0 | $0 |
| Loop 3 RL (local) | $0 (overnight) | $0 |
| **Local compute total** | | **$0 marginal API spend** |

SDPO reduces teacher usage by handling most failures locally before escalating to teacher trace surgery.

## VRAM Management

The single GPU serves double duty:
- **Serving phase** (~8-20GB): Ollama runs Qwen for inference during Loops 1-2
- **Training phase** (~8GB via Unsloth 4-bit): Ollama stops, Unsloth loads model for LoRA training

Phase transitions are automatic — the VRAM scheduler stops Ollama (with retry + nvidia-smi verification), runs training, then restarts serving.

## Scaling Beyond 27B

The default is the 27B dense model. The older Qwen3.6 35B-A3B sparse model below fits this setup; the newer Qwen4-35B-A3B does not (its Ollama builds are 36GB or more), so it is not suggested for a 32GB card. To experiment with the 3.6 sparse model:

1. Download: `huggingface-cli download Qwen/Qwen3.6-35B-A3B --local-dir models/Qwen3.6-35B-A3B`
2. Pull: `ollama pull qwen3.6:35b-a3b`
3. Change `model.name`, `model.base_ollama_model`, and `model.hf_model_path` in `config/master.yaml`
4. Re-run the smoke tests before starting a long training loop

Optional: Build [Madreag's TurboQuant fork](https://github.com/Madreag/turbo3-cuda) for 4.6x KV cache compression on the RTX 5090 — enables 262K+ context for the 27B model.

## License

MIT
