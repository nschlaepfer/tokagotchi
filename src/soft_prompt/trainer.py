"""GPU training loop for one skill's soft prompt (CSPD-style).

Nothing in this module runs at import time and ``torch`` is imported only
inside functions, so the rest of the package (and the test suite) works on a
CPU-only machine without the training extra installed.

Recipe, from the CSPD paper (arXiv 2611.27376):

* frozen student; the only trainable tensor is the soft prompt ``P``
  (``L x d``, ``L = 256`` by default), kept in FP32 while the backbone runs
  in BF16 (here: Unsloth 4-bit, like Loop 2's SFT launcher);
* ``P`` is initialised from randomly sampled rows of the vocabulary
  embedding table (seed 42);
* loss: negative log-likelihood of the teacher response, averaged over that
  response's tokens, then over the batch;
* optimiser: Muon (momentum 0.95, Nesterov, 5 Newton-Schulz iterations,
  update rescaled to RMS ``0.2 * lr``), cosine schedule 0.03 -> 0.003 over
  200 updates, no warmup, global batch 64, gradient clip 1.0. AdamW
  (betas 0.9/0.999, no weight decay, 0.01 -> 0.001) is available instead.

The Muon update here follows the publicly described algorithm; no code from
the paper's repository is used.
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.soft_prompt.compose import META_FILENAME, TENSOR_FILENAME, SoftPromptRecord
from src.soft_prompt.layout import (
    ExampleLayout,
    build_example_layout,
    choose_context_prefix,
    example_key,
    split_rendered_chat,
)
from src.soft_prompt.schedule import cosine_lr
from src.soft_prompt.traces import SkillDataset

if TYPE_CHECKING:
    from src.config import SoftPromptConfig

logger = logging.getLogger(__name__)

CSPD_CITATION = "Composable Soft Prompt Distillation (CSPD), arXiv:2611.27376"

# Quintic Newton-Schulz coefficients commonly used with Muon.
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz_orthogonalize(matrix: Any, steps: int = 5, eps: float = 1e-7) -> Any:
    """Approximately orthogonalise a 2-D tensor (the core of a Muon step)."""
    import torch

    a, b, c = _NS_COEFFS
    x = matrix.to(torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.T
    return x


class MuonSingle:
    """Muon for the single soft-prompt matrix.

    ``step(lr)`` applies momentum (optionally Nesterov), orthogonalises the
    update with Newton-Schulz, and rescales it so its RMS is ``rms_scale * lr``.
    """

    def __init__(
        self,
        param: Any,
        *,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms_scale: float = 0.2,
    ) -> None:
        import torch

        self.param = param
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.rms_scale = rms_scale
        self._buf = torch.zeros_like(param, dtype=torch.float32)

    def step(self, lr: float) -> None:
        import torch

        grad = self.param.grad
        if grad is None:
            return
        grad = grad.to(torch.float32)
        self._buf.mul_(self.momentum).add_(grad)
        update = grad + self.momentum * self._buf if self.nesterov else self._buf
        ortho = newton_schulz_orthogonalize(update, steps=self.ns_steps)
        rms = ortho.pow(2).mean().sqrt().clamp_min(1e-12)
        with torch.no_grad():
            self.param.add_(ortho * (self.rms_scale * lr / rms), alpha=-1.0)

    def zero_grad(self) -> None:
        self.param.grad = None


def load_frozen_student(base_model_path: str, max_seq_length: int, load_in_4bit: bool = True) -> tuple[Any, Any]:
    """Load the student with every weight frozen. Returns ``(model, tokenizer)``."""
    try:
        from unsloth import FastModel

        model, processor = FastModel.from_pretrained(
            model_name=base_model_path,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
        )
    except ImportError:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": torch.bfloat16}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
        model = AutoModelForCausalLM.from_pretrained(base_model_path, **kwargs)
        processor = AutoTokenizer.from_pretrained(base_model_path)

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def prepare_layouts(
    dataset: SkillDataset,
    tokenizer: Any,
    cfg: "SoftPromptConfig",
    *,
    max_seq_length: int,
) -> tuple[list[ExampleLayout], int]:
    """Tokenise a skill's examples into layouts. Returns ``(layouts, skipped)``."""

    def render(messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    pieces: list[tuple[str, list[int], list[int], list[int]]] = []
    skipped = 0
    for example in dataset.examples:
        try:
            chat = split_rendered_chat(render, example["messages"])
        except ValueError as exc:
            logger.debug("Skipping example: %s", exc)
            skipped += 1
            continue
        pieces.append((
            example_key(example["messages"]),
            _encode(tokenizer, chat.before_slot),
            _encode(tokenizer, chat.after_slot),
            _encode(tokenizer, chat.completion),
        ))

    # Prefix F is drawn from other examples' prompt tokens in the same skill.
    pool = [after for _, _, after, _ in pieces]
    layouts: list[ExampleLayout] = []
    for idx, (key, before, after, completion) in enumerate(pieces):
        prefix = choose_context_prefix(
            key,
            pool,
            own_index=idx,
            fraction=cfg.prefix_fraction,
            min_tokens=cfg.prefix_min_tokens,
            max_tokens=cfg.prefix_max_tokens,
        )
        layout = build_example_layout(
            before,
            after,
            completion,
            num_virtual_tokens=cfg.num_virtual_tokens,
            prefix_ids=prefix,
            max_seq_length=max_seq_length,
        )
        if layout is None:
            skipped += 1
            continue
        layouts.append(layout)
    return layouts, skipped


def _batch_loss(model: Any, embed: Any, soft_prompt: Any, layouts: list[ExampleLayout]) -> Any:
    """Mean over examples of the per-token NLL of each assistant response."""
    import torch
    import torch.nn.functional as F

    device = embed.weight.device
    dtype = embed.weight.dtype
    rows: list[Any] = []
    for layout in layouts:
        def ids(seq: tuple[int, ...]) -> Any:
            return embed(torch.tensor(seq, dtype=torch.long, device=device))

        parts = [ids(layout.before_ids)]
        if layout.prefix_ids:
            parts.append(ids(layout.prefix_ids).detach())  # frozen, no loss
        parts.append(soft_prompt.to(device=device, dtype=dtype))
        parts.append(ids(layout.after_ids))
        parts.append(ids(layout.completion_ids))
        rows.append(torch.cat(parts, dim=0))

    max_len = max(row.shape[0] for row in rows)
    hidden = rows[0].shape[1]
    inputs = torch.zeros(len(rows), max_len, hidden, dtype=dtype, device=device)
    attention = torch.zeros(len(rows), max_len, dtype=torch.long, device=device)
    for i, row in enumerate(rows):
        inputs[i, : row.shape[0]] = row
        attention[i, : row.shape[0]] = 1

    logits = model(inputs_embeds=inputs, attention_mask=attention).logits
    losses = []
    for i, layout in enumerate(layouts):
        start = layout.prompt_length
        end = layout.total_length
        # Position t predicts token t + 1.
        pred = logits[i, start - 1 : end - 1].float()
        target = torch.tensor(layout.completion_ids, dtype=torch.long, device=pred.device)
        losses.append(F.cross_entropy(pred, target, reduction="mean"))
    return torch.stack(losses).mean()


def train_skill_prompt(
    dataset: SkillDataset,
    cfg: "SoftPromptConfig",
    *,
    base_model_path: str,
    output_dir: str | Path,
    max_seq_length: int,
) -> SoftPromptRecord:
    """Train and save one skill's soft prompt. Needs a GPU and the training extra.

    Callers must check ``soft_prompt.enabled`` and the autonomous-SFT safety
    gate first; ``scripts/run_soft_prompt_loop.py train`` does both.
    """
    import torch

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    model, tokenizer = load_frozen_student(base_model_path, max_seq_length, cfg.load_in_4bit)
    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    layouts, skipped = prepare_layouts(dataset, tokenizer, cfg, max_seq_length=max_seq_length)
    if len(layouts) < cfg.min_examples_per_skill:
        raise ValueError(
            f"Skill {dataset.skill!r} has {len(layouts)} usable examples "
            f"(need {cfg.min_examples_per_skill}; {skipped} skipped)"
        )

    embed = model.get_input_embeddings()
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
    rows = torch.randint(0, embed.weight.shape[0], (cfg.num_virtual_tokens,), generator=generator)
    init = embed.weight[rows.to(embed.weight.device)].detach().to(torch.float32).clone()
    soft_prompt = torch.nn.Parameter(init)

    if cfg.optimizer == "muon":
        optimizer: Any = MuonSingle(soft_prompt)
    elif cfg.optimizer == "adamw":
        optimizer = torch.optim.AdamW([soft_prompt], lr=cfg.learning_rate, betas=(0.9, 0.999), weight_decay=0.0)
    else:
        raise ValueError("soft_prompt.optimizer must be 'muon' or 'adamw'")

    micro = max(1, cfg.micro_batch_size)
    order: list[int] = []
    started = time.time()
    for update in range(cfg.total_updates):
        lr = cosine_lr(update, cfg.total_updates, cfg.learning_rate, cfg.min_learning_rate)
        batch: list[ExampleLayout] = []
        while len(batch) < cfg.global_batch_size:
            if not order:
                order = list(range(len(layouts)))
                rng.shuffle(order)
            batch.append(layouts[order.pop()])

        total = 0.0
        for chunk_start in range(0, len(batch), micro):
            chunk = batch[chunk_start : chunk_start + micro]
            loss = _batch_loss(model, embed, soft_prompt, chunk) * (len(chunk) / len(batch))
            loss.backward()
            total += float(loss.detach())

        torch.nn.utils.clip_grad_norm_([soft_prompt], cfg.grad_clip)
        if cfg.optimizer == "muon":
            optimizer.step(lr)
        else:
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
        optimizer.zero_grad()

        if update % 10 == 0 or update == cfg.total_updates - 1:
            logger.info(
                "soft prompt %s: update %d/%d loss=%.4f lr=%.4g",
                dataset.skill, update + 1, cfg.total_updates, total, lr,
            )

    directory = Path(output_dir) / dataset.skill
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(soft_prompt.detach().cpu(), directory / TENSOR_FILENAME)
    meta = {
        "skill": dataset.skill,
        "num_virtual_tokens": cfg.num_virtual_tokens,
        "hidden_size": int(soft_prompt.shape[1]),
        "base_model": base_model_path,
        "num_examples": len(layouts),
        "skipped_examples": skipped,
        "sources": dict(dataset.sources),
        "optimizer": cfg.optimizer,
        "total_updates": cfg.total_updates,
        "seed": cfg.seed,
        "train_seconds": round(time.time() - started, 1),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": CSPD_CITATION,
    }
    (directory / META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return SoftPromptRecord.from_meta(directory, meta)


def compose_inputs_embeds(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    prompt_dirs: list[str | Path],
) -> tuple[Any, Any]:
    """Build ``(inputs_embeds, attention_mask)`` with prompts ``P1..Pk`` composed.

    The prompts are concatenated in the given order with no separator, so the
    last one sits closest to the question. Pass the result to
    ``model.generate(inputs_embeds=..., attention_mask=...)``. Ollama cannot
    take soft prompts, so this needs a Hugging Face (or vLLM prompt-embeds)
    serving path. Check the context cost first with
    :func:`src.soft_prompt.compose.plan_composition`.
    """
    import torch

    def render(msgs: list[dict[str, str]], add_generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)

    chat = split_rendered_chat(render, messages, for_inference=True)
    embed = model.get_input_embeddings()
    device, dtype = embed.weight.device, embed.weight.dtype

    def ids(text: str) -> Any:
        return embed(torch.tensor(_encode(tokenizer, text), dtype=torch.long, device=device))

    prompts = [
        torch.load(Path(d) / TENSOR_FILENAME, map_location=device).to(dtype)
        for d in prompt_dirs
    ]
    with torch.no_grad():
        row = torch.cat([ids(chat.before_slot), *prompts, ids(chat.after_slot)], dim=0)
    inputs = row.unsqueeze(0)
    attention = torch.ones(inputs.shape[:2], dtype=torch.long, device=device)
    return inputs, attention
