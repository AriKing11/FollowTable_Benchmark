"""Stable, path-safe result helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .data import normalize_table_id


def ranking_item(table_id: str, score: float) -> dict[str, Any]:
    return {"path": normalize_table_id(table_id), "score": float(score)}


def write_json_atomic(data: Any, path: str | Path, *, indent: int | None = 2) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=indent)
            handle.write("\n")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def load_results(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Retrieval results must be a JSON list")
    return data


def candidate_paths(ranked_results: list[dict[str, Any]], top_n: int) -> list[str]:
    """Return the real top-N pool without injecting ground-truth documents."""
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    return [item["path"] for item in ranked_results[:top_n]]
