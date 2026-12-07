"""Single source of truth for turning a task example into model tokens.

Every method (oracle LoRA, multi-task LoRA, T2L, baselines) goes through these functions,
so prompt formatting can never silently differ between training and evaluation.

* ``adapter`` format: the user turn is just the example input. The adapter must carry the task.
* ``instruction`` format: description (+ optional k-shot demos) are prepended in the user turn;
  used by the zero-shot / in-context baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

IGNORE_INDEX = -100


def build_user_message(
    input_text: str,
    instruction: str | None = None,
    demos: Sequence[dict[str, Any]] | None = None,
) -> str:
    if instruction is None and not demos:
        return input_text
    parts: list[str] = []
    if instruction:
        parts.append(instruction.strip())
    for i, d in enumerate(demos or [], 1):
        parts.append(f"Example {i}:\nInput: {d['input']}\nOutput: {d['output']}")
    parts.append(f"Now complete the following.\nInput: {input_text}\nOutput:" if demos else input_text)
    return "\n\n".join(parts)


def prompt_text(
    tokenizer: Any,
    input_text: str,
    instruction: str | None = None,
    demos: Sequence[dict[str, Any]] | None = None,
) -> str:
    messages = [{"role": "user", "content": build_user_message(input_text, instruction, demos)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@dataclass
class Encoded:
    input_ids: list[int]
    labels: list[int]  # IGNORE_INDEX on prompt tokens; supervised on target + end-of-turn
    n_prompt: int

    def __len__(self) -> int:
        return len(self.input_ids)


def encode_example(
    tokenizer: Any,
    input_text: str,
    output_text: str,
    instruction: str | None = None,
    demos: Sequence[dict[str, Any]] | None = None,
) -> Encoded:
    p = prompt_text(tokenizer, input_text, instruction, demos)
    prompt_ids: list[int] = tokenizer(p, add_special_tokens=False)["input_ids"]
    end = tokenizer.eos_token or ""
    target_ids: list[int] = tokenizer(output_text.strip() + end, add_special_tokens=False)["input_ids"]
    return Encoded(
        input_ids=prompt_ids + target_ids,
        labels=[IGNORE_INDEX] * len(prompt_ids) + target_ids,
        n_prompt=len(prompt_ids),
    )


def collate(batch: Sequence[Encoded], pad_id: int) -> dict[str, Any]:
    """Right-pads a list of encoded examples into tensors."""
    import torch

    n = max(len(e) for e in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
    attn = torch.zeros((len(batch), n), dtype=torch.long)
    for i, e in enumerate(batch):
        L = len(e)
        ids[i, :L] = torch.tensor(e.input_ids)
        labels[i, :L] = torch.tensor(e.labels)
        attn[i, :L] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}
