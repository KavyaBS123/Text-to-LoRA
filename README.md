# Text-to-LoRA (small-scale reimplementation)

Generate a LoRA adapter for a frozen `Qwen2.5-0.5B-Instruct` from a plain-English task description
("Classify movie reviews as positive or negative") in **one forward pass of a hypernetwork**, with no
fine-tuning at inference, and measure where that breaks on tasks it never saw.

> **Prior work.** This is a small-scale reimplementation and analysis of
> **Text-to-LoRA: Instant Transformer Adaption** (Charakorn, Cetin, Tang, Lange; Sakana AI, ICML 2025,
> [arXiv:2506.06105](https://arxiv.org/abs/2506.06105), [code](https://github.com/SakanaAI/text-to-lora)).
> The method is theirs; this repo makes no novel method claim. Its contribution is a single-GPU
> reproduction, a held-out evaluation against a nearest-neighbour retrieval baseline, and a failure analysis.
>
> Tasks come from **Super-NaturalInstructions** (Wang et al., EMNLP 2022,
> [arXiv:2204.07705](https://arxiv.org/abs/2204.07705)).

**Status:** work in progress. See [`PROGRESS.md`](PROGRESS.md) for what is done and the current numbers.

## Layout

```
configs/            YAML configs (dataclass-typed: t2l/config.py)
t2l/data/           task registry, SNI download/filter/split, paraphrase generation, prompt formatting
t2l/oracle/         per-task oracle LoRAs + multi-task LoRA            (Phase 2)
t2l/hypernet/       encoder, hypernetwork, functional LoRA application (Phase 3-4)
t2l/eval/           metrics, evaluation, baselines, failure analysis   (Phase 5-6)
demo/api, demo/web  FastAPI backend + Next.js frontend                 (Phase 7)
scripts/            sanity checks and entry points
tests/              unit tests
```

## Task suite (Phase 1)

182 English Super-NaturalInstructions tasks with short inputs/outputs and clean automatic metrics
(exact-match accuracy for classification, ROUGE-L for short generation):

| split | tasks | what it tests |
|---|---|---|
| `train` | 150 (49 SNI categories, ≤8 per category) | the hypernetwork's training set |
| `heldout` | 18 (one per large category) | **in-family** generalization: unseen task, seen category |
| `hard_heldout` | 14 (8 categories absent from train) | **out-of-family** generalization |

* Whole tasks are held out, not examples. No held-out task shares an underlying **source dataset** with a
  training task (SNI derives many tasks from one dataset; leaving them in would leak inputs). Residual
  verbatim input overlap is reported per task in `data/split_report.json` (max 9%).
* Per task: 100 eval examples, up to 500 train examples, all ≤ 512 tokens in the chat format.
* Descriptions: the SNI one-line summary is the canonical description. An LLM generates 10 paraphrases
  across 10 styles, from terse to formal spec. 3 per task are reserved for evaluation and never sampled in training.

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
python -m t2l.data.build_tasks                 # ~5 min on a laptop, no GPU (downloads ~1 GB from GitHub)
python -m t2l.data.descriptions                # paraphrases; GPU recommended (Qwen2.5-7B-Instruct)
python scripts/sanity_tasks.py                 # walks 3 tasks end to end
pytest -q
```

## Data

Task data: Super-NaturalInstructions (Apache-2.0), downloaded at build time and not redistributed
beyond the task registry (`data/tasks.jsonl`).
