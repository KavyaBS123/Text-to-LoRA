"""Phase 1 sanity check: walk 3 tasks (one per split) end to end.

    python scripts/sanity_tasks.py

Prints registry entry -> descriptions -> raw example -> chat-formatted prompt -> token/label
mask -> metric on the gold answer, and asserts the invariants later phases rely on.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_from_disk  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from t2l.config import DataConfig, load_config  # noqa: E402
from t2l.data.formatting import IGNORE_INDEX, encode_example, prompt_text  # noqa: E402
from t2l.data.tasks import TaskRegistry  # noqa: E402
from t2l.eval.metrics import score  # noqa: E402
from t2l.utils import resolve  # noqa: E402


def main() -> None:
    cfg = load_config(DataConfig, "configs/data.yaml")
    reg = TaskRegistry(cfg.data_dir)
    tok = AutoTokenizer.from_pretrained(cfg.model.base_model)
    slug = cfg.model.base_model.replace("/", "__")
    tokd = load_from_disk(str(resolve(cfg.data_dir) / "tokenized" / slug))

    counts = Counter(t.split for t in reg.tasks)
    print(f"registry: {len(reg)} tasks {dict(counts)}")
    ids = [t.id for t in reg.tasks]
    assert len(ids) == len(set(ids)), "duplicate task ids"
    train_cats = {t.category for t in reg.split("train")}
    assert not {t.category for t in reg.split("hard_heldout")} & train_cats, "hard held-out category in train"

    for split in ("train", "heldout", "hard_heldout"):
        t = reg.split(split)[0]
        ex = reg.examples(t.id)
        e0 = ex["eval"][0]
        print("\n" + "=" * 100)
        print(f"[{split}] {t.id}  category={t.category}  group={t.group}  metric={t.metric}")
        print(f"  n_train={t.n_train} n_eval={t.n_eval} labels={t.labels or '-'}")
        print(f"  canonical: {t.canonical}")
        for d in t.descriptions[1:]:
            print(f"  [{d.use:5s}] ({d.style}) {d.text}")
        if len(t.descriptions) == 1:
            print("  (no paraphrases yet - run t2l.data.descriptions)")
        print(f"  definition: {t.definition[:200]}...")
        print(f"  input : {e0['input'][:300]!r}")
        print(f"  output: {e0['output']!r}  refs={e0['references'][:3]}")
        print("  --- adapter-format prompt ---")
        print("  " + prompt_text(tok, e0["input"]).replace("\n", "\n  ")[:600])
        enc = encode_example(tok, e0["input"], e0["output"])
        tgt = [x for x in enc.labels if x != IGNORE_INDEX]
        print(f"  tokens={len(enc)} prompt={enc.n_prompt} supervised={len(tgt)} -> {tok.decode(tgt)!r}")
        assert len(enc) <= cfg.model.max_seq_len
        assert tok.decode(tgt) == e0["output"].strip() + tok.eos_token
        gold = score(t.metric, e0["output"], e0["references"])
        print(f"  metric({t.metric}) on gold = {gold:.3f}")
        assert gold == 1.0
        assert t.n_eval == cfg.n_eval_examples and cfg.min_train_examples <= t.n_train <= cfg.max_train_examples
        # Cached tokenized row must match on-the-fly encoding.
        row = tokd.filter(lambda r: r["task_id"] == t.id and r["part"] == "eval" and r["idx"] == 0)[0]
        assert row["input_ids"] == enc.input_ids and row["labels"] == enc.labels
        print("  cached tokenization matches ✓")
    print("\nsanity OK")


if __name__ == "__main__":
    main()
