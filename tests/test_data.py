from __future__ import annotations

import random

import pytest

from t2l.config import DataConfig, DescriptionConfig, load_config
from t2l.data.build_tasks import Candidate, analyze, select_and_split, source_key
from t2l.data.descriptions import assign_uses, parse_paraphrases, validate
from t2l.data.formatting import IGNORE_INDEX, Encoded, build_user_message, collate, encode_example
from t2l.data.sni import SNIIndexRow
from t2l.data.tasks import Description, Task
from t2l.eval.metrics import exact_match, in_label_set, normalize, rouge_l


def _row(tid: str, cat: str = "Sentiment Analysis") -> SNIIndexRow:
    return SNIIndexRow(tid, "Classifying sentiment.", cat, ["Reviews"], "English", "English")


def _cfg(**kw: object) -> DataConfig:
    cfg = DataConfig(n_eval_examples=10, min_train_examples=20, max_train_examples=50)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


# ---- formatting -------------------------------------------------------------------------


def test_user_message_adapter_format_is_raw_input() -> None:
    assert build_user_message("hello") == "hello"


def test_user_message_instruction_and_demos() -> None:
    msg = build_user_message("x3", "Do it.", [{"input": "x1", "output": "y1"}, {"input": "x2", "output": "y2"}])
    assert msg.startswith("Do it.")
    assert "Example 2:\nInput: x2\nOutput: y2" in msg
    assert msg.endswith("Input: x3\nOutput:")


class _CharTok:
    """Minimal tokenizer stand-in: one token per character."""

    eos_token = "#"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):  # type: ignore[no-untyped-def]
        return f"<u>{messages[-1]['content']}<a>"

    def __call__(self, text, add_special_tokens=False):  # type: ignore[no-untyped-def]
        return {"input_ids": [ord(c) for c in text]}


def test_encode_masks_prompt_and_supervises_target_plus_eos() -> None:
    e = encode_example(_CharTok(), "in", " out ")
    assert e.n_prompt == len("<u>in<a>")
    assert all(x == IGNORE_INDEX for x in e.labels[: e.n_prompt])
    assert "".join(chr(x) for x in e.labels[e.n_prompt :]) == "out#"
    assert len(e.input_ids) == len(e.labels)


def test_collate_right_pads() -> None:
    b = collate([Encoded([1, 2, 3], [-100, 2, 3], 1), Encoded([4], [4], 0)], pad_id=0)
    assert b["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert b["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


@pytest.mark.slow
def test_encode_with_real_qwen_tokenizer() -> None:
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except OSError:
        pytest.skip("tokenizer not available offline")
    e = encode_example(tok, "I loved it", "positive")
    assert tok.decode(e.input_ids[e.n_prompt :]) == "positive<|im_end|>"
    assert "<|im_start|>assistant\n" in tok.decode(e.input_ids[: e.n_prompt])


# ---- metrics ----------------------------------------------------------------------------


def test_metrics() -> None:
    assert normalize("  The Positive. ") == "positive"
    assert exact_match("positive", ["Positive"]) == 1.0
    assert exact_match("neg", ["negative"]) == 0.0
    assert rouge_l("the cat sat", ["the cat sat"]) == pytest.approx(1.0)
    assert 0 < rouge_l("a cat sat down", ["the cat sat"]) < 1
    assert in_label_set("Negative", ["positive", "negative"]) == 1.0


# ---- task construction ------------------------------------------------------------------


def _raw(outputs: list[str], n: int = 60) -> dict:
    return {
        "Definition": ["Decide the sentiment."],
        "Instances": [{"input": f"text {i}", "output": [outputs[i % len(outputs)]]} for i in range(n)],
    }


def test_analyze_detects_classification() -> None:
    c = analyze(_row("task1_a_b"), _raw(["Positive", "Negative"]), _cfg())
    assert c.ok and c.metric == "exact_match" and c.labels == ["Negative", "Positive"]


def test_analyze_generation_uses_rouge() -> None:
    raw = {"Definition": ["Summarize."], "Instances": [{"input": f"t{i}", "output": [f"summary {i}"]} for i in range(60)]}
    assert analyze(_row("task2_x_y", "Summarization"), raw, _cfg()).metric == "rougeL"


def test_analyze_rejects_degenerate_labels_and_handles_blank_outputs() -> None:
    raw = _raw(["yes"] * 19 + ["no"])
    raw["Instances"].append({"input": "blank", "output": ["   "]})
    c = analyze(_row("task3_a_b"), raw, _cfg())
    assert not c.ok and "degenerate" in c.reason


def test_analyze_rejects_small_tasks() -> None:
    assert not analyze(_row("task4_a_b"), _raw(["a", "b"], n=5), _cfg()).ok


def test_source_key() -> None:
    assert source_key("task1312_amazonreview_polarity_classification") == "amazonreview"


def _cand(tid: str, cat: str) -> Candidate:
    return Candidate(_row(tid, cat), True, "ok", "exact_match", ["a", "b"], "", [], {})


def test_split_holds_out_categories_and_sources() -> None:
    passing = {
        "Sentiment Analysis": [_cand(f"task{i}_src{i}_s", "Sentiment Analysis") for i in range(5)],
        "Textual Entailment": [_cand(f"task{10+i}_nli{i}_s", "Textual Entailment") for i in range(5)],
        "Irony Detection": [_cand("task99_src1_irony", "Irony Detection")],  # shares src1 with sentiment
    }
    cfg = _cfg(hard_heldout_categories=["Irony Detection"], n_heldout_in_family=2, n_train_tasks=100)
    s = select_and_split(passing, cfg)
    train_cats = {c.row.category for c in s["train"]}
    assert "Irony Detection" not in train_cats
    held_src = {source_key(c.row.task_id) for c in s["heldout"] + s["hard_heldout"]}
    assert not held_src & {source_key(c.row.task_id) for c in s["train"]}
    assert len(s["heldout"]) == 2 and {c.row.category for c in s["heldout"]} <= train_cats


# ---- descriptions -----------------------------------------------------------------------


def _task() -> Task:
    return Task("task1_a_b", "train", "Sentiment Analysis", "sentiment", "exact_match", "Classify sentiment.",
                "def", descriptions=[Description("Classify sentiment.", "canonical")])


def test_parse_paraphrases_tolerates_fences() -> None:
    raw = 'Sure!\n```json\n[{"style": "terse", "text": "Label sentiment"}, "plain string"]\n```'
    assert parse_paraphrases(raw) == [{"style": "terse", "text": "Label sentiment"}, {"style": "", "text": "plain string"}]
    assert parse_paraphrases("no json here") == []


def test_validate_dedupes_and_drops_canonical() -> None:
    t = _task()
    out = validate([{"style": "", "text": "Classify sentiment!"}, {"style": "", "text": "Rate the mood"},
                    {"style": "", "text": "rate the mood."}], t, [t.canonical])
    assert [o["text"] for o in out] == ["Rate the mood"]


def test_assign_uses_is_deterministic_and_counts() -> None:
    cfg = DescriptionConfig(n_eval_paraphrases=3)
    paras = [{"style": "s", "text": f"p{i}"} for i in range(10)]
    a, b = assign_uses(_task(), paras, cfg), assign_uses(_task(), paras, cfg)
    assert [d.use for d in a] == [d.use for d in b]
    assert sum(d.use == "eval" for d in a) == 3


def test_training_never_samples_eval_paraphrases() -> None:
    t = _task()
    t.descriptions += [Description("seen", "paraphrase", use="train"), Description("unseen", "paraphrase", use="eval")]
    rng = random.Random(0)
    assert "unseen" not in {t.sample_description(rng, "train") for _ in range(200)}
    assert t.sample_description(rng, "eval") == "unseen"


def test_task_json_roundtrip() -> None:
    t = _task()
    assert Task.from_json(t.to_json()) == t


def test_config_overrides() -> None:
    cfg = load_config(DataConfig, "configs/data.yaml", ["n_train_tasks=3", "model.max_seq_len=256"])
    assert cfg.n_train_tasks == 3 and cfg.model.max_seq_len == 256
    with pytest.raises(KeyError):
        load_config(DataConfig, None, ["nope=1"])


def test_validate_rejects_paraphrases_with_wrong_labels() -> None:
    t = _task()
    t.labels = ["yes", "no"]
    out = validate([{"style": "terse", "text": "Output either 'useful' or 'not useful'."},
                    {"style": "terse", "text": "Answer 'yes' or 'no'."},
                    {"style": "made-up", "text": "Is the context helpful?"}], t, [t.canonical])
    assert [o["text"] for o in out] == ["Answer 'yes' or 'no'.", "Is the context helpful?"]
    assert out[1]["style"] == ""
