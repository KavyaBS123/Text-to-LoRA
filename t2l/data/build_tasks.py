"""Phase 1: download, filter, format and split the task suite.

    python -m t2l.data.build_tasks --config configs/data.yaml

Outputs (under ``data_dir``):
    tasks.jsonl                 task registry (descriptions = canonical only until descriptions.py runs)
    examples/<task_id>.json     {"train": [...], "eval": [...]} with input/output/references
    stats/<task_id>.json        per-candidate filter stats + accept/reject reason (download cache)
    tokenized/<model_slug>/     HF dataset of adapter-format token ids for every example
    split_report.json           counts per split / category / group

Splits hold out whole TASKS. ``hard_heldout`` tasks come from SNI categories that contribute
no task at all to ``train``. ``heldout`` tasks come from categories that stay in ``train``.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from t2l.config import DataConfig, load_config
from t2l.data import sni
from t2l.data.formatting import encode_example
from t2l.data.tasks import Description, Task, examples_path, group_of, save_tasks
from t2l.eval.metrics import normalize
from t2l.utils import get_logger, read_jsonl, resolve, seed_everything, stable_hash, write_json

log = get_logger("build_tasks")

# Keep at most this many shuffled instances in memory per task before length filtering.
_POOL = 1500


@dataclass
class Candidate:
    row: sni.SNIIndexRow
    ok: bool
    reason: str
    metric: str = ""
    labels: list[str] | None = None
    definition: str = ""
    pool: list[dict[str, Any]] | None = None  # shuffled {"input","output","references"}
    stats: dict[str, Any] | None = None


def _pct(xs: list[int], q: float) -> float:
    xs = sorted(xs)
    return float(xs[min(len(xs) - 1, int(q * len(xs)))]) if xs else 0.0


def analyze(row: sni.SNIIndexRow, raw: dict[str, Any], cfg: DataConfig) -> Candidate:
    insts = [
        {"input": i["input"], "output": [o for o in i["output"] if o.strip()]}
        for i in raw.get("Instances", [])
        if any(o.strip() for o in i.get("output", [])) and i.get("input", "").strip()
    ]
    definition = " ".join(raw.get("Definition", [])).strip()
    stats: dict[str, Any] = {"n_instances": len(insts)}
    need = cfg.n_eval_examples + cfg.min_train_examples
    if len(insts) < need:
        return Candidate(row, False, f"too few instances ({len(insts)} < {need})", stats=stats)

    in_chars = [len(i["input"]) for i in insts]
    out_chars = [len(i["output"][0]) for i in insts]
    stats |= {
        "median_input_chars": statistics.median(in_chars),
        "p95_output_chars": _pct(out_chars, 0.95),
    }
    if stats["median_input_chars"] > cfg.max_median_input_chars:
        return Candidate(row, False, "inputs too long", stats=stats)
    if stats["p95_output_chars"] > cfg.max_p95_output_chars:
        return Candidate(row, False, "outputs too long", stats=stats)

    # Classification if a handful of normalized labels covers (almost) every instance.
    firsts = Counter(normalize(i["output"][0]) for i in insts)
    top = firsts.most_common(cfg.max_classes)
    coverage = sum(c for _, c in top) / len(insts)
    stats |= {"n_distinct_outputs": len(firsts), "top_label_coverage": coverage}
    metric, labels = "rougeL", None
    if len(top) >= 2 and coverage >= cfg.class_coverage and len(firsts) <= 4 * cfg.max_classes:
        metric = "exact_match"
        keep = {k for k, _ in top}
        # Canonical surface form = most frequent raw spelling of each normalized label.
        surface: dict[str, Counter[str]] = defaultdict(Counter)
        for i in insts:
            n = normalize(i["output"][0])
            if n in keep:
                surface[n][i["output"][0].strip()] += 1
        labels = sorted(s.most_common(1)[0][0] for s in surface.values())
        insts = [i for i in insts if normalize(i["output"][0]) in keep]
        majority = top[0][1] / sum(c for _, c in top)
        stats["majority_class_frac"] = majority
        if majority > 0.9:
            return Candidate(row, False, f"degenerate label distribution ({majority:.2f})", stats=stats)

    rng = random.Random(stable_hash(row.task_id) ^ cfg.seed)
    rng.shuffle(insts)
    seen: set[str] = set()
    pool: list[dict[str, Any]] = []
    for i in insts:
        key = i["input"].strip()
        if key in seen:
            continue
        seen.add(key)
        outs = [o.strip() for o in i["output"] if o.strip()]
        pool.append({"input": key, "output": outs[0], "references": outs})
        if len(pool) >= _POOL:
            break
    return Candidate(row, True, "ok", metric, labels, definition, pool, stats)


def _cache_file(row: sni.SNIIndexRow, cfg: DataConfig) -> Any:
    # Key the cache on every setting analyze() depends on, so changing a filter invalidates it.
    keys = (cfg.seed, cfg.n_eval_examples, cfg.min_train_examples, cfg.max_median_input_chars,
            cfg.max_p95_output_chars, cfg.max_classes, cfg.class_coverage)
    tag = f"{stable_hash(repr(keys)):x}"[:8]
    return resolve(cfg.data_dir) / "cache" / f"candidates_{tag}" / f"{row.task_id}.json"


def _download_and_analyze(row: sni.SNIIndexRow, cfg: DataConfig) -> Candidate:
    """Analysis results are cached per task, so reruns never re-download SNI files."""
    cf = _cache_file(row, cfg)
    if cf.exists():
        d = json.loads(cf.read_text())
        return Candidate(row, d["ok"], d["reason"], d["metric"], d["labels"], d["definition"], d["pool"], d["stats"])
    try:
        raw = sni.fetch_task(cfg.sni_raw_base, row.task_id)
        cand = analyze(row, raw, cfg)
    except Exception as e:  # pragma: no cover - network / malformed file
        return Candidate(row, False, f"failed: {type(e).__name__}: {e}")
    write_json(cf, {"ok": cand.ok, "reason": cand.reason, "metric": cand.metric, "labels": cand.labels,
                    "definition": cand.definition, "pool": cand.pool, "stats": cand.stats})
    return cand


def finalize_examples(cand: Candidate, tokenizer: Any, cfg: DataConfig) -> Candidate:
    """Token-length filter, then carve eval (first) and train (rest) from the shuffled pool."""
    assert cand.pool is not None
    fitting = [
        ex
        for ex in cand.pool
        if len(encode_example(tokenizer, ex["input"], ex["output"])) <= cfg.model.max_seq_len
    ]
    n_eval = cfg.n_eval_examples
    if len(fitting) < n_eval + cfg.min_train_examples:
        cand.ok, cand.reason = False, f"too few examples fit {cfg.model.max_seq_len} tokens ({len(fitting)})"
        return cand
    cand.pool = fitting[: n_eval + cfg.max_train_examples]
    return cand


def _round_robin(by_cat: dict[str, list[Candidate]], n: int, cap: int) -> list[Candidate]:
    out: list[Candidate] = []
    cats = sorted(by_cat, key=lambda c: (-len(by_cat[c]), c))
    depth = 0
    while len(out) < n and depth < cap:
        progressed = False
        for c in cats:
            if depth < len(by_cat[c]) and len(out) < n:
                out.append(by_cat[c][depth])
                progressed = True
        if not progressed:
            break
        depth += 1
    return out


def source_key(task_id: str) -> str:
    """Underlying source dataset, read off the SNI name: task1312_amazonreview_polarity_... -> amazonreview.

    SNI derives many tasks from one dataset (same inputs, different question). Held-out tasks must
    not share a source with any training task, or "generalization" is partly input memorization.
    """
    parts = task_id.split("_")
    return parts[1].lower() if len(parts) > 1 else task_id


def select_and_split(passing: dict[str, list[Candidate]], cfg: DataConfig) -> dict[str, list[Candidate]]:
    hard = set(cfg.hard_heldout_categories)
    splits: dict[str, list[Candidate]] = {"train": [], "heldout": [], "hard_heldout": []}
    for cat in sorted(hard):
        splits["hard_heldout"] += passing.get(cat, [])[: cfg.max_per_hard_category]

    rest = {c: list(v) for c, v in passing.items() if c not in hard and v}
    held_sources = {source_key(c.row.task_id) for c in splits["hard_heldout"]}
    # How many passing tasks share each source: held-out picks prefer sources unique to one task,
    # so removing their siblings from train costs as little as possible.
    src_count = Counter(source_key(c.row.task_id) for v in rest.values() for c in v)

    # In-family held-out: one task from each of the largest categories that keep >= 2 for training.
    eligible = sorted((c for c in rest if len(rest[c]) >= 3), key=lambda c: (-len(rest[c]), c))
    for cat in eligible[: cfg.n_heldout_in_family]:
        pick = min(reversed(rest[cat]), key=lambda k: src_count[source_key(k.row.task_id)])
        rest[cat].remove(pick)
        splits["heldout"].append(pick)
        held_sources.add(source_key(pick.row.task_id))

    rest = {c: [k for k in v if source_key(k.row.task_id) not in held_sources] for c, v in rest.items()}
    splits["train"] = _round_robin(rest, cfg.n_train_tasks, cfg.max_per_category_train)
    return splits


def _quota(cat: str, cfg: DataConfig) -> int:
    if cat in cfg.hard_heldout_categories:
        return cfg.max_per_hard_category
    return cfg.max_per_category_train + 1  # +1 so the category can donate an in-family held-out task


def collect_candidates(cfg: DataConfig) -> dict[str, list[Candidate]]:
    data_dir = resolve(cfg.data_dir)
    index = sni.fetch_index(cfg.sni_raw_base)
    excluded = sni.fetch_excluded(cfg.sni_raw_base)
    rows = [
        r
        for r in index
        if r.input_language == "English"
        and r.output_language == "English"
        and r.task_id not in excluded
        and r.category not in cfg.excluded_categories
    ]
    by_cat: dict[str, list[sni.SNIIndexRow]] = defaultdict(list)
    for r in rows:
        by_cat[r.category].append(r)
    for c in by_cat:
        by_cat[c].sort(key=lambda r: stable_hash(f"{cfg.seed}:{r.task_id}"))
    log.info("%d English candidate tasks across %d categories", len(rows), len(by_cat))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model.base_model)
    passing: dict[str, list[Candidate]] = defaultdict(list)
    cursor = {c: 0 for c in by_cat}
    stats_dir = data_dir / "stats"
    round_ = 0
    while True:
        todo: list[sni.SNIIndexRow] = []
        for c, rs in by_cat.items():
            missing = _quota(c, cfg) - len(passing[c])
            while missing > 0 and cursor[c] < len(rs):
                todo.append(rs[cursor[c]])
                cursor[c] += 1
                missing -= 1
        if not todo:
            break
        round_ += 1
        log.info("round %d: analysing %d tasks", round_, len(todo))
        with ThreadPoolExecutor(cfg.download_workers) as ex:
            cands = list(ex.map(lambda r: _download_and_analyze(r, cfg), todo))
        for cand in cands:
            if cand.ok:
                cand = finalize_examples(cand, tok, cfg)
            write_json(
                stats_dir / f"{cand.row.task_id}.json",
                {"task_id": cand.row.task_id, "category": cand.row.category, "ok": cand.ok,
                 "reason": cand.reason, "metric": cand.metric, "stats": cand.stats},
            )
            if cand.ok:
                passing[cand.row.category].append(cand)
            else:
                cand.pool = None  # free memory
    for c in passing:  # restore deterministic hash order (threads + rounds may interleave)
        passing[c].sort(key=lambda k: stable_hash(f"{cfg.seed}:{k.row.task_id}"))
    return passing


def to_task(cand: Candidate, split: str, cfg: DataConfig) -> Task:
    assert cand.pool is not None
    ev = cand.pool[: cfg.n_eval_examples]
    tr = cand.pool[cfg.n_eval_examples :]
    write_json(examples_path(cand.row.task_id, cfg.data_dir), {"train": tr, "eval": ev})
    return Task(
        id=cand.row.task_id,
        split=split,  # type: ignore[arg-type]
        category=cand.row.category,
        group=group_of(cand.row.category),
        metric=cand.metric,  # type: ignore[arg-type]
        summary=cand.row.summary,
        definition=cand.definition,
        domains=cand.row.domains,
        labels=cand.labels or [],
        n_train=len(tr),
        n_eval=len(ev),
        descriptions=[Description(text=cand.row.summary, kind="canonical", style="sni_summary")],
    )


def cache_tokenized(tasks: list[Task], cfg: DataConfig) -> None:
    """Adapter-format token ids for every example, saved as one HF dataset."""
    from datasets import Dataset
    from transformers import AutoTokenizer

    from t2l.data.tasks import load_examples

    tok = AutoTokenizer.from_pretrained(cfg.model.base_model)
    cols: dict[str, list[Any]] = defaultdict(list)
    for t in tasks:
        exs = load_examples(t.id, cfg.data_dir)
        for part in ("train", "eval"):
            for i, ex in enumerate(exs[part]):
                enc = encode_example(tok, ex["input"], ex["output"])
                cols["task_id"].append(t.id)
                cols["part"].append(part)
                cols["idx"].append(i)
                cols["input_ids"].append(enc.input_ids)
                cols["labels"].append(enc.labels)
    slug = cfg.model.base_model.replace("/", "__")
    out = resolve(cfg.data_dir) / "tokenized" / slug
    Dataset.from_dict(dict(cols)).save_to_disk(str(out))
    log.info("cached %d tokenized examples -> %s", len(cols["task_id"]), out)


def input_overlap(tasks: list[Task], cfg: DataConfig) -> dict[str, float]:
    """Fraction of each held-out task's eval inputs that appear verbatim in ANY train task.

    SNI often derives several tasks from one source dataset; this flags that leakage path.
    """
    from t2l.data.tasks import load_examples

    train_inputs: set[str] = set()
    for t in tasks:
        if t.split == "train":
            exs = load_examples(t.id, cfg.data_dir)
            train_inputs.update(normalize(e["input"]) for e in exs["train"] + exs["eval"])
    out: dict[str, float] = {}
    for t in tasks:
        if t.split != "train":
            ev = load_examples(t.id, cfg.data_dir)["eval"]
            out[t.id] = sum(normalize(e["input"]) in train_inputs for e in ev) / max(1, len(ev))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    args = ap.parse_args(argv)
    cfg = load_config(DataConfig, args.config, args.overrides)
    seed_everything(cfg.seed)

    passing = collect_candidates(cfg)
    splits = select_and_split(passing, cfg)

    # Preserve any descriptions generated by an earlier run.
    old: dict[str, list[Description]] = {}
    tp = resolve(cfg.data_dir) / "tasks.jsonl"
    if tp.exists():
        old = {r["id"]: [Description(**d) for d in r["descriptions"]] for r in read_jsonl(tp)}

    tasks: list[Task] = []
    for split, cands in splits.items():
        for c in cands:
            t = to_task(c, split, cfg)
            if t.id in old and len(old[t.id]) > 1:
                t.descriptions = old[t.id]
            tasks.append(t)
    save_tasks(tasks, cfg.data_dir)
    cache_tokenized(tasks, cfg)

    overlap = input_overlap(tasks, cfg)
    train_cats = {t.category for t in tasks if t.split == "train"}
    leaked = sorted({t.category for t in tasks if t.split == "hard_heldout"} & train_cats)
    assert not leaked, f"hard held-out categories leaked into train: {leaked}"
    report = {
        split: {
            "n_tasks": sum(t.split == split for t in tasks),
            "metrics": dict(Counter(t.metric for t in tasks if t.split == split)),
            "categories": dict(Counter(t.category for t in tasks if t.split == split)),
            "groups": dict(Counter(t.group for t in tasks if t.split == split)),
        }
        for split in ("train", "heldout", "hard_heldout")
    }
    report["heldout_eval_input_overlap_with_train"] = overlap
    report["passing_per_category"] = {c: len(v) for c, v in sorted(passing.items())}
    write_json(resolve(cfg.data_dir) / "split_report.json", report)
    for split in ("train", "heldout", "hard_heldout"):
        r = report[split]
        log.info("%s: %d tasks, metrics=%s, groups=%s", split, r["n_tasks"], r["metrics"], r["groups"])
    hi = {k: v for k, v in overlap.items() if v > 0.1}
    if hi:
        log.warning("held-out tasks with >10%% eval inputs seen in train tasks: %s", hi)


if __name__ == "__main__":
    main()
