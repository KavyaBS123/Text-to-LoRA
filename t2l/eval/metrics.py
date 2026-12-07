"""Task metrics. Classification -> exact match accuracy; short generation -> ROUGE-L (F)."""

from __future__ import annotations

import re
import string
from functools import lru_cache
from typing import Sequence

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation and articles, squash whitespace."""
    t = text.lower().strip()
    t = _PUNCT.sub(" ", t)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return _WS.sub(" ", t).strip()


def exact_match(prediction: str, references: Sequence[str]) -> float:
    p = normalize(prediction)
    return float(any(p == normalize(r) for r in references))


@lru_cache(maxsize=1)
def _scorer():  # type: ignore[no-untyped-def]
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(prediction: str, references: Sequence[str]) -> float:
    s = _scorer()
    return max(s.score(r, prediction)["rougeL"].fmeasure for r in references) if references else 0.0


def in_label_set(prediction: str, labels: Sequence[str]) -> float:
    """Format-only correctness: is the prediction *some* valid label (right or wrong)?"""
    p = normalize(prediction)
    return float(any(p == normalize(lab) for lab in labels))


def score(metric: str, prediction: str, references: Sequence[str]) -> float:
    if metric == "exact_match":
        return exact_match(prediction, references)
    if metric == "rougeL":
        return rouge_l(prediction, references)
    raise ValueError(f"unknown metric {metric!r}")
