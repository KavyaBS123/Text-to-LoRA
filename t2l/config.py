"""Config system: plain YAML files mapped onto typed dataclasses.

Usage:
    cfg = load_config(DataConfig, "configs/data.yaml", overrides=["train_tasks=150"])

Overrides use dotted keys (``a.b=c``); values are parsed as YAML scalars.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

T = TypeVar("T")

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    fallback_model: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    max_seq_len: int = 512


@dataclass
class DataConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 0
    # Where the SNI raw files live upstream.
    sni_raw_base: str = "https://raw.githubusercontent.com/allenai/natural-instructions/master"
    data_dir: str = "data"
    # Split sizes.
    n_train_tasks: int = 150
    n_heldout_in_family: int = 18
    max_per_category_train: int = 8
    # Whole SNI categories that never appear in training ("hard held-out").
    hard_heldout_categories: list[str] = field(default_factory=list)
    max_per_hard_category: int = 2
    # Categories we never use (no clean automatic metric, or not text-in/text-out).
    excluded_categories: list[str] = field(default_factory=list)
    # Per-task example budget.
    max_train_examples: int = 500
    n_eval_examples: int = 100
    min_train_examples: int = 200
    # Filters for "short inputs and outputs".
    max_median_input_chars: int = 1200
    max_p95_output_chars: int = 160
    # Classification detection: <= this many distinct outputs covering >= coverage of instances.
    max_classes: int = 12
    class_coverage: float = 0.97
    download_workers: int = 8


@dataclass
class DescriptionConfig:
    backend: str = "hf"  # hf | openai | none
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key_env: str = "OPENAI_API_KEY"
    n_paraphrases: int = 10
    n_eval_paraphrases: int = 3
    temperature: float = 0.9
    max_new_tokens: int = 1200
    max_attempts: int = 3
    seed: int = 0
    data_dir: str = "data"


def _coerce(tp: Any, value: Any) -> Any:
    if is_dataclass(tp) and isinstance(value, dict):
        return from_dict(tp, value)  # type: ignore[arg-type]
    return value


def from_dict(cls: type[T], d: dict[str, Any]) -> T:
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(d) - known
    if unknown:
        raise KeyError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {k: _coerce(hints[k], v) for k, v in d.items()}
    return cls(**kwargs)


def _set_dotted(d: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def load_config(cls: type[T], path: str | Path | None = None, overrides: list[str] | None = None) -> T:
    raw: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        raw = yaml.safe_load(p.read_text()) or {}
    for ov in overrides or []:
        k, _, v = ov.partition("=")
        _set_dotted(raw, k.strip(), yaml.safe_load(v))
    return from_dict(cls, raw)


def to_dict(cfg: Any) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
