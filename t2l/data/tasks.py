"""Task registry: one record per task in ``data/tasks.jsonl``.

A task carries its split, its SNI category ("family", the unit we hold out for the hard
split), a coarse group used for plots, its metric, its descriptions, and pointers to cached
examples.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from t2l.utils import read_jsonl, resolve, write_jsonl

Split = Literal["train", "heldout", "hard_heldout"]
Metric = Literal["exact_match", "rougeL"]

# Coarse groups for plotting/analysis. Hold-out decisions are made on the SNI *category*.
CATEGORY_GROUP: dict[str, str] = {
    "Sentiment Analysis": "sentiment",
    "Stance Detection": "sentiment",
    "Irony Detection": "sentiment",
    "Textual Entailment": "nli",
    "Fact Verification": "nli",
    "Answer Verification": "nli",
    "Question Answering": "qa",
    "Answerability Classification": "qa",
    "Question Understanding": "qa",
    "Fill in The Blank": "qa",
    "Text Completion": "qa",
    "Information Extraction": "extraction",
    "Named Entity Recognition": "extraction",
    "Keyword Tagging": "extraction",
    "Overlap Extraction": "extraction",
    "Pos Tagging": "extraction",
    "Entity Generation": "extraction",
    "Entity Relation Classification": "extraction",
    "Paraphrasing": "rewriting",
    "Question Rewriting": "rewriting",
    "Text Simplification": "rewriting",
    "Style Transfer": "rewriting",
    "Sentence Compression": "rewriting",
    "Sentence Expansion": "rewriting",
    "Grammar Error Correction": "rewriting",
    "Sentence Perturbation": "rewriting",
    "Summarization": "rewriting",
    "Title Generation": "rewriting",
    "Data to Text": "format_conversion",
    "Text to Code": "format_conversion",
    "Code to Text": "format_conversion",
    "Number Conversion": "format_conversion",
    "Program Execution": "format_conversion",
    "Commonsense Classification": "reasoning",
    "Mathematics": "reasoning",
    "Cause Effect Classification": "reasoning",
    "Word Analogy": "reasoning",
    "Coreference Resolution": "reasoning",
    "Sentence Ordering": "reasoning",
    "Question Decomposition": "reasoning",
    "Word Semantics": "reasoning",
    "Word Relation Classification": "reasoning",
    "Linguistic Probing": "reasoning",
    "Preposition Prediction": "reasoning",
    "Toxic Language Detection": "toxicity",
    "Stereotype Detection": "toxicity",
    "Gender Classification": "toxicity",
    "Text Categorization": "topic",
    "Spam Classification": "topic",
    "Text Matching": "topic",
    "Dialogue Act Recognition": "dialogue",
    "Dialogue State Tracking": "dialogue",
    "Speaker Identification": "dialogue",
    "Speaker Relation Classification": "dialogue",
    "Negotiation Strategy Detection": "dialogue",
    "Intent Identification": "dialogue",
    "Coherence Classification": "linguistic_quality",
    "Text Quality Evaluation": "linguistic_quality",
    "Grammar Error Detection": "linguistic_quality",
    "Spelling Error Detection": "linguistic_quality",
    "Punctuation Error Detection": "linguistic_quality",
    "Discourse Connective Identification": "linguistic_quality",
    "Discourse Relation Classification": "linguistic_quality",
}


def group_of(category: str) -> str:
    return CATEGORY_GROUP.get(category, "other")


@dataclass
class Description:
    text: str
    kind: str  # canonical | paraphrase
    style: str = ""
    use: Literal["train", "eval"] = "train"


@dataclass
class Task:
    id: str
    split: Split
    category: str
    group: str
    metric: Metric
    summary: str
    definition: str
    domains: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)  # label set for classification tasks
    n_train: int = 0
    n_eval: int = 0
    descriptions: list[Description] = field(default_factory=list)
    source: str = "super-natural-instructions"

    # ---- descriptions -------------------------------------------------------------------
    @property
    def canonical(self) -> str:
        for d in self.descriptions:
            if d.kind == "canonical":
                return d.text
        raise ValueError(f"task {self.id} has no canonical description")

    def descriptions_for(self, use: Literal["train", "eval"]) -> list[str]:
        return [d.text for d in self.descriptions if d.use == use]

    def sample_description(self, rng: random.Random, use: Literal["train", "eval"] = "train") -> str:
        pool = self.descriptions_for(use) or [self.canonical]
        return rng.choice(pool)

    # ---- io -------------------------------------------------------------------------------
    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Task:
        d = dict(d)
        d["descriptions"] = [Description(**x) for x in d.get("descriptions", [])]
        return cls(**d)


def tasks_path(data_dir: str | Path = "data") -> Path:
    return resolve(data_dir) / "tasks.jsonl"


def examples_path(task_id: str, data_dir: str | Path = "data") -> Path:
    return resolve(data_dir) / "examples" / f"{task_id}.json"


def load_tasks(data_dir: str | Path = "data", split: Split | None = None) -> list[Task]:
    tasks = [Task.from_json(r) for r in read_jsonl(tasks_path(data_dir))]
    return [t for t in tasks if split is None or t.split == split]


def save_tasks(tasks: list[Task], data_dir: str | Path = "data") -> None:
    write_jsonl(tasks_path(data_dir), (t.to_json() for t in tasks))


def load_examples(task_id: str, data_dir: str | Path = "data") -> dict[str, list[dict[str, Any]]]:
    """Returns {"train": [...], "eval": [...]}; each example is {"input", "output", "references"}."""
    return json.loads(examples_path(task_id, data_dir).read_text())


class TaskRegistry:
    """In-memory view of the suite with convenience lookups."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = data_dir
        self.tasks = load_tasks(data_dir)
        self.by_id = {t.id: t for t in self.tasks}

    def split(self, split: Split) -> list[Task]:
        return [t for t in self.tasks if t.split == split]

    def __getitem__(self, task_id: str) -> Task:
        return self.by_id[task_id]

    def __len__(self) -> int:
        return len(self.tasks)

    def examples(self, task_id: str) -> dict[str, list[dict[str, Any]]]:
        return load_examples(task_id, self.data_dir)
