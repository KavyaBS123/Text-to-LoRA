"""Thin client for Super-NaturalInstructions (Wang et al., 2022) raw files on GitHub."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import requests


@dataclass
class SNIIndexRow:
    task_id: str
    summary: str
    category: str
    domains: list[str]
    input_language: str
    output_language: str


def _get(url: str, retries: int = 4, timeout: int = 120) -> requests.Response:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as e:  # pragma: no cover - network
            last = e
            time.sleep(2**attempt)
    raise RuntimeError(f"failed to fetch {url}: {last}")


def fetch_index(base: str) -> list[SNIIndexRow]:
    """Parses tasks/README.md, which lists every task with category and languages."""
    text = _get(f"{base}/tasks/README.md").text
    rows: list[SNIIndexRow] = []
    for line in text.splitlines():
        if not line.startswith("`task"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 6:
            continue
        rows.append(
            SNIIndexRow(
                task_id=parts[0].strip("`"),
                summary=parts[1],
                category=parts[2],
                domains=[d.strip() for d in parts[3].split(",") if d.strip()],
                input_language=parts[4],
                output_language=parts[5],
            )
        )
    return rows


def fetch_excluded(base: str) -> set[str]:
    text = _get(f"{base}/splits/default/excluded_tasks.txt").text
    return {t.strip() for t in text.splitlines() if t.strip()}


def fetch_task(base: str, task_id: str) -> dict[str, Any]:
    return json.loads(_get(f"{base}/tasks/{task_id}.json").content)
