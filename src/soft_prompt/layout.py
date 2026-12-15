"""Token layout for soft-prompt training and inference.

Following CSPD, a skill's soft prompt sits inside the system message, right
after the system header and before the original system text::

    <system header> [prefix F] [soft prompt P, L vectors] <system text> <user turn> ... <assistant response>

* ``prefix F`` is only used in training, on about half of the examples
  (picked by a hash of the example's content). It is 128 to 256 tokens of
  *other* examples' prompt text from the same skill, embedded with the frozen
  embedding table and excluded from the loss. It teaches the prompt to work
  when other context (for example another skill's prompt) comes before it.
* Only the assistant response tokens carry the loss.

Everything here works on plain strings and lists of token ids, so it can be
tested without a tokenizer or ``torch``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Sequence

# Marks where the soft prompt goes when a chat is rendered as text. Uses
# invisible separator characters so it never collides with real content.
SOFT_PROMPT_SENTINEL = "⁣<|soft_prompt|>⁣"

RenderFn = Callable[[list[dict[str, str]], bool], str]
"""``render(messages, add_generation_prompt) -> text``, e.g. a wrapper around
``tokenizer.apply_chat_template(messages, tokenize=False, ...)``."""


@dataclass(frozen=True)
class RenderedChat:
    """A chat rendered as text and split around the soft-prompt slot."""

    before_slot: str
    """Text up to and including the system header."""
    after_slot: str
    """Rest of the prompt, ending where the assistant response starts."""
    completion: str
    """The assistant response the loss is computed on (empty at inference)."""


def _with_slot(messages: Sequence[dict[str, str]], sentinel: str) -> list[dict[str, str]]:
    msgs = [dict(m) for m in copy.deepcopy(list(messages))]
    if not msgs or msgs[0].get("role") != "system":
        msgs.insert(0, {"role": "system", "content": ""})
    msgs[0]["content"] = sentinel + msgs[0].get("content", "")
    return msgs


def split_rendered_chat(
    render: RenderFn,
    messages: Sequence[dict[str, str]],
    *,
    for_inference: bool = False,
    sentinel: str = SOFT_PROMPT_SENTINEL,
) -> RenderedChat:
    """Render ``messages`` and split them at the soft-prompt slot.

    For training, the last message must be the assistant response; everything
    before it is prompt. For inference, all messages are prompt and the text
    ends with the template's generation prompt.

    A system message is added (empty) when the chat has none, because the
    soft prompt lives inside the system message.
    """
    msgs = _with_slot(messages, sentinel)

    if for_inference:
        prompt_text = render(msgs, True)
        completion = ""
    else:
        if msgs[-1].get("role") != "assistant":
            raise ValueError("Training examples must end with an assistant message")
        full_text = render(msgs, False)
        prompt_text = render(msgs[:-1], True)
        # Some templates render the final assistant turn slightly differently
        # from the bare generation prompt, so split at the common prefix.
        shared = os.path.commonprefix([full_text, prompt_text])
        prompt_text, completion = shared, full_text[len(shared):]
        if not completion.strip():
            raise ValueError("Rendered chat has an empty assistant response")

    idx = prompt_text.find(sentinel)
    if idx < 0:
        raise ValueError("Chat template dropped the system message; cannot place the soft prompt")
    return RenderedChat(
        before_slot=prompt_text[:idx],
        after_slot=prompt_text[idx + len(sentinel):],
        completion=completion,
    )


def example_key(messages: Sequence[dict[str, Any]]) -> str:
    """Stable content hash used to pick prefixes deterministically."""
    payload = json.dumps(list(messages), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def choose_context_prefix(
    key: str,
    pool: Sequence[Sequence[int]],
    *,
    own_index: int | None,
    fraction: float = 0.5,
    min_tokens: int = 128,
    max_tokens: int = 256,
) -> list[int]:
    """Pick the random context prefix F for one example, or ``[]`` for none.

    ``key`` is the example's :func:`example_key`; ``pool`` holds the prompt
    token ids of every example of the same skill, and ``own_index`` is this
    example's position in it (it is never used for its own prefix). The same
    key always gets the same answer, so training is reproducible.
    """
    if fraction <= 0 or max_tokens <= 0:
        return []
    digest = hashlib.sha256(("prefix:" + key).encode("utf-8")).hexdigest()
    if int(digest[:16], 16) / float(1 << 64) >= fraction:
        return []

    low, high = sorted((max(min_tokens, 0), max_tokens))
    target = low + int(digest[16:24], 16) % (high - low + 1)
    candidates = [i for i in range(len(pool)) if i != own_index and pool[i]]
    if not candidates or target == 0:
        return []

    start = int(digest[24:32], 16) % len(candidates)
    prefix: list[int] = []
    for offset in range(len(candidates)):
        prefix.extend(pool[candidates[(start + offset) % len(candidates)]])
        if len(prefix) >= target:
            break
    return prefix[:target]


@dataclass(frozen=True)
class ExampleLayout:
    """Token positions of one training example."""

    before_ids: tuple[int, ...]
    prefix_ids: tuple[int, ...]
    num_virtual_tokens: int
    after_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]

    @property
    def slot_start(self) -> int:
        return len(self.before_ids) + len(self.prefix_ids)

    @property
    def prompt_length(self) -> int:
        return self.slot_start + self.num_virtual_tokens + len(self.after_ids)

    @property
    def total_length(self) -> int:
        return self.prompt_length + len(self.completion_ids)

    def loss_mask(self) -> list[int]:
        """1 for assistant-response positions, 0 everywhere else."""
        return [0] * self.prompt_length + [1] * len(self.completion_ids)


def build_example_layout(
    before_ids: Sequence[int],
    after_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    num_virtual_tokens: int,
    prefix_ids: Sequence[int] = (),
    max_seq_length: int | None = None,
) -> ExampleLayout | None:
    """Lay out one example, trimming the optional prefix to fit.

    Returns ``None`` when the example does not fit in ``max_seq_length`` even
    without a prefix; such examples are skipped rather than truncated, since
    cutting the prompt or the response would change what is being taught.
    """
    if not completion_ids:
        return None
    prefix = list(prefix_ids)
    if max_seq_length is not None:
        fixed = len(before_ids) + num_virtual_tokens + len(after_ids) + len(completion_ids)
        if fixed > max_seq_length:
            return None
        room = max_seq_length - fixed
        prefix = prefix[:room]
    return ExampleLayout(
        before_ids=tuple(before_ids),
        prefix_ids=tuple(prefix),
        num_virtual_tokens=num_virtual_tokens,
        after_ids=tuple(after_ids),
        completion_ids=tuple(completion_ids),
    )
