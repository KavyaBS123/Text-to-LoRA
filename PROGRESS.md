# Progress

_Last updated: 2026-12-07_

## Done
- **Phase 0, scaffold.** Package `t2l/` (data / oracle / hypernet / eval), YAML + dataclass configs with
  dotted CLI overrides, seeding and IO utils, pytest suite.
- **Phase 1, task suite** (`python -m t2l.data.build_tasks`).
  - 875 English SNI tasks → filtered by category (open-ended generation and non-English excluded) → 385 analysed
    → 273 passed the filters (≥300 instances, median input ≤1200 chars, p95 output ≤160 chars, non-degenerate
    labels, ≥300 examples fitting in 512 tokens).
  - Split: **150 train** (49 categories, 87 exact-match / 63 ROUGE-L), **18 in-family held-out**
    (13 EM / 5 ROUGE-L), **14 hard held-out** from 8 categories absent from training
    (Cause-Effect, Coherence, Dialogue Act, Irony, Number Conversion, Spam, Stance, Word Analogy).
  - Held-out tasks share no source dataset with train tasks. Verbatim eval-input overlap with train is
    9% for `task868_mawps…`, ≤2% for the rest, 0 for most.
  - Cached tokenization: 106,662 examples in `data/tokenized/Qwen__Qwen2.5-0.5B-Instruct`.
  - `scripts/sanity_tasks.py` passes (3 tasks, one per split, end to end); 19 unit tests pass.
- **Paraphrase pipeline** (`python -m t2l.data.descriptions`) is implemented and smoke-tested on 3 tasks with
  Qwen2.5-1.5B on CPU/MPS.

## Open issues
- **Paraphrases are not generated for the full suite yet.** The 1.5B smoke run gave poor paraphrases (for example
  `'useful'/'not useful'` for a yes/no task), so I added a filter that rejects paraphrases quoting labels
  outside the task's label set. The full run should use Qwen2.5-7B-Instruct on a GPU (roughly 182 prompts,
  about 10–15 min on a 4090) or an OpenAI-compatible API. Spot-check the output before Phase 4.
- The canonical description is the SNI one-line summary. Some summaries are terse or awkward; paraphrases
  cover the variety.
- Round-robin selection gives each category about 3–4 train tasks (diversity over depth). Sentiment has only 4 train tasks.
- Qwen's chat template injects its default system prompt. This is consistent across all methods, by design.

## Next step
Phase 2, oracle LoRAs. Needs a GPU. Plan: smoke run (3 tasks, 50 steps, loss curve) → GPU-hour estimate →
confirm → full 150 + multi-task LoRA.
