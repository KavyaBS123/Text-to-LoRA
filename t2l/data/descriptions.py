"""Generate paraphrased task descriptions with an LLM.

    python -m t2l.data.descriptions --config configs/descriptions.yaml            # all tasks, resumable
    python -m t2l.data.descriptions backend=openai model=gpt-4o-mini               # any OpenAI-compatible API

Each task keeps its canonical description (the SNI one-line summary) and gains
``n_paraphrases`` LLM paraphrases spanning length, register and specificity. ``n_eval_paraphrases``
of them are marked ``use="eval"``: they are NEVER sampled in training, so evaluation always uses
unseen wording (for held-out tasks every description is unseen anyway).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from typing import Any, Protocol

from t2l.config import DescriptionConfig, load_config
from t2l.data.tasks import Description, Task, load_examples, load_tasks, save_tasks
from t2l.eval.metrics import normalize
from t2l.utils import get_logger, seed_everything, stable_hash

log = get_logger("descriptions")

STYLES: list[tuple[str, str]] = [
    ("terse", "at most 8 words, like a label on a button"),
    ("one_sentence", "one plain, neutral sentence"),
    ("casual_request", "a casual request a user might type into a chatbot"),
    ("detailed", "2-3 sentences of precise instructions including the exact expected output format"),
    ("question", "phrased as a question to the assistant"),
    ("label_explicit", "explicitly names the allowed outputs or output shape"),
    ("domain_focused", "mentions what kind of text the inputs are (reviews, tweets, news, dialogue, ...)"),
    ("formal_spec", "a formal spec of the form 'Given <input>, output <output>.'"),
    ("teacher", "explains the task as a teacher would to a student, 2 sentences"),
    ("keywords", "a compressed keyword-style note, no full sentence"),
]

PROMPT = """You write task descriptions for an AI system. Below is a text-processing task.

Task summary: {summary}
Original instructions: {definition}
{labels}Example input: {ex_input}
Example output: {ex_output}

Write {n} DIFFERENT descriptions of this task, one per style below. Each must be accurate and
self-contained: someone who reads only that description should know what to do with an input
and what the output should look like. Do not copy the example, do not mention dataset names.

Styles:
{styles}

Return ONLY a JSON list of objects with keys "style" and "text", in the same order as the styles."""


class Backend(Protocol):
    def generate(self, prompts: list[str]) -> list[str]: ...


class HFBackend:
    def __init__(self, cfg: DescriptionConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.model, padding_side="left")
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.bfloat16 if device == "cuda" else torch.float16 if device == "mps" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype).to(device).eval()
        self.device = device

    def generate(self, prompts: list[str]) -> list[str]:
        import torch

        texts = [
            self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        batch = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **batch,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=True,
                temperature=self.cfg.temperature,
                top_p=0.95,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            )
        return self.tok.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)


class OpenAIBackend:
    def __init__(self, cfg: DescriptionConfig) -> None:
        self.cfg = cfg
        self.key = os.environ.get(cfg.openai_api_key_env, "")
        if not self.key:
            raise RuntimeError(f"set ${cfg.openai_api_key_env} for the openai backend")

    def generate(self, prompts: list[str]) -> list[str]:
        import requests

        outs = []
        for p in prompts:
            r = requests.post(
                f"{self.cfg.openai_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={
                    "model": self.cfg.model,
                    "messages": [{"role": "user", "content": p}],
                    "temperature": self.cfg.temperature,
                    "max_tokens": self.cfg.max_new_tokens,
                },
                timeout=120,
            )
            r.raise_for_status()
            outs.append(r.json()["choices"][0]["message"]["content"])
        return outs


def build_prompt(task: Task, ex: dict[str, Any], n: int) -> str:
    styles = "\n".join(f"{i}. {name}: {how}" for i, (name, how) in enumerate(STYLES[:n], 1))
    labels = f"Allowed outputs: {', '.join(task.labels)}\n" if task.labels else ""
    return PROMPT.format(
        summary=task.summary,
        definition=task.definition[:1500],
        labels=labels,
        ex_input=ex["input"][:600],
        ex_output=ex["output"][:200],
        n=n,
        styles=styles,
    )


def parse_paraphrases(raw: str) -> list[dict[str, str]]:
    """Extracts the first JSON list in the response; tolerant of code fences and chatter."""
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and isinstance(it.get("text"), str):
            out.append({"style": str(it.get("style", "")), "text": it["text"].strip()})
        elif isinstance(it, str):
            out.append({"style": "", "text": it.strip()})
    return out


_QUOTED = re.compile(r"""['"‘“]([^'"’”]{1,24})['"’”]""")


def wrong_labels(text: str, task: Task) -> list[str]:
    """Quoted short strings that look like output labels but are not in the task's label set.

    Catches unfaithful paraphrases such as "output 'useful' or 'not useful'" for a yes/no task.
    """
    if not task.labels:
        return []
    allowed = {normalize(lab) for lab in task.labels}
    return [q for q in _QUOTED.findall(text) if len(q.split()) <= 3 and normalize(q) not in allowed]


def validate(cands: list[dict[str, str]], task: Task, existing: list[str]) -> list[dict[str, str]]:
    seen = {normalize(x) for x in existing}
    valid_styles = {s for s, _ in STYLES}
    keep = []
    for c in cands:
        t = c["text"]
        n = normalize(t)
        if not (3 <= len(t) <= 700) or n in seen or task.id in t or wrong_labels(t, task):
            continue
        if c["style"] not in valid_styles:
            c = {"style": "", "text": t}
        seen.add(n)
        keep.append(c)
    return keep


def assign_uses(task: Task, paras: list[dict[str, str]], cfg: DescriptionConfig) -> list[Description]:
    rng = random.Random(stable_hash(task.id) ^ cfg.seed)
    order = list(range(len(paras)))
    rng.shuffle(order)
    eval_idx = set(order[: cfg.n_eval_paraphrases])
    return [
        Description(text=p["text"], kind="paraphrase", style=p["style"], use="eval" if i in eval_idx else "train")
        for i, p in enumerate(paras)
    ]


def make_backend(cfg: DescriptionConfig) -> Backend:
    if cfg.backend == "hf":
        return HFBackend(cfg)
    if cfg.backend == "openai":
        return OpenAIBackend(cfg)
    raise ValueError(f"unknown backend {cfg.backend!r}")


def run(cfg: DescriptionConfig, only: list[str] | None = None, batch_size: int = 4) -> None:
    tasks = load_tasks(cfg.data_dir)
    todo = [
        t
        for t in tasks
        if (only is None or t.id in only) and sum(d.kind == "paraphrase" for d in t.descriptions) < cfg.n_paraphrases
    ]
    log.info("%d/%d tasks need paraphrases", len(todo), len(tasks))
    if not todo or cfg.backend == "none":
        return
    backend = make_backend(cfg)
    for b in range(0, len(todo), batch_size):
        chunk = todo[b : b + batch_size]
        got: dict[str, list[dict[str, str]]] = {t.id: [] for t in chunk}
        for _attempt in range(cfg.max_attempts):
            need = [t for t in chunk if len(got[t.id]) < cfg.n_paraphrases]
            if not need:
                break
            prompts = [build_prompt(t, load_examples(t.id, cfg.data_dir)["train"][0], cfg.n_paraphrases) for t in need]
            for t, raw in zip(need, backend.generate(prompts)):
                fresh = validate(parse_paraphrases(raw), t, [t.canonical] + [p["text"] for p in got[t.id]])
                got[t.id] = (got[t.id] + fresh)[: cfg.n_paraphrases]
        for t in chunk:
            if len(got[t.id]) < cfg.n_paraphrases:
                log.warning("%s: only %d paraphrases after %d attempts", t.id, len(got[t.id]), cfg.max_attempts)
            canon = [d for d in t.descriptions if d.kind == "canonical"]
            t.descriptions = canon + assign_uses(t, got[t.id], cfg)
        save_tasks(tasks, cfg.data_dir)  # checkpoint after every chunk (resumable)
        log.info("done %d/%d", min(b + batch_size, len(todo)), len(todo))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/descriptions.yaml")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these task ids")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(DescriptionConfig, args.config, args.overrides)
    seed_everything(cfg.seed)
    run(cfg, args.only, args.batch_size)


if __name__ == "__main__":
    main()
