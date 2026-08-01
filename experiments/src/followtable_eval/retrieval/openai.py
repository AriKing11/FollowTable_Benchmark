"""OpenAI-compatible embedding baseline with explicit failure handling."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..data import ReleasedDataset
from ..results import ranking_item
from .base import BaseRetriever


class OpenAIEmbeddingRetriever(BaseRetriever):
    def __init__(self, *args, max_retries: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_retries = max_retries
        self.client: Any = None
        self._table_ids: list[str] = []
        self._table_matrix: np.ndarray | None = None

    def load_model(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("OpenAI retrieval requires `pip install openai`") from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for openai-v3-large")
        options: dict[str, str] = {"api_key": api_key}
        base_url = os.environ.get("OPENAI_BASE_URL")
        if base_url:
            options["base_url"] = base_url
        self.client = OpenAI(**options)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        truncated = [text[: self.max_text_length] for text in texts]
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model_source, input=truncated
                )
                embeddings = [item.embedding for item in response.data]
                if len(embeddings) != len(truncated):
                    raise RuntimeError(
                        f"Embedding API returned {len(embeddings)} vectors for "
                        f"{len(truncated)} inputs"
                    )
                return np.asarray(embeddings, dtype=np.float32)
            except Exception as exc:  # the SDK exposes multiple transport error types
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2**attempt, 16))
        raise RuntimeError("Embedding API failed after retries; no zero vectors were written") from last_error

    def _fingerprint(self, dataset: ReleasedDataset) -> str:
        records = [
            (
                table_id,
                dataset.table_path(table_id).stat().st_size,
                dataset.table_path(table_id).stat().st_mtime_ns,
            )
            for table_id in dataset.table_ids
        ]
        payload = json.dumps(
            {
                "schema": 1,
                "dataset": dataset.name,
                "model_source_fingerprint": hashlib.sha256(
                    self.model_source.encode()
                ).hexdigest(),
                "provider_fingerprint": hashlib.sha256(
                    os.environ.get("OPENAI_BASE_URL", "official-openai").encode()
                ).hexdigest(),
                "max_text_length": self.max_text_length,
                "tables": records,
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    def _cache_path(self, dataset: ReleasedDataset) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / dataset.name / self.config.key / "table_embeddings.npz"

    def build_index(self, dataset: ReleasedDataset) -> None:
        fingerprint = self._fingerprint(dataset)
        cache_path = self._cache_path(dataset)
        if cache_path and cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) == fingerprint:
                    self._table_ids = cached["table_ids"].tolist()
                    self._table_matrix = cached["embeddings"].astype(np.float32)
                    return

        ids: list[str] = []
        matrices = []
        batch_ids: list[str] = []
        batch_texts: list[str] = []

        def flush() -> None:
            if not batch_texts:
                return
            matrices.append(self._encode(batch_texts))
            ids.extend(batch_ids)
            batch_ids.clear()
            batch_texts.clear()

        for table_id, text in dataset.iter_table_texts():
            if not text.strip():
                continue
            batch_ids.append(table_id)
            batch_texts.append(text)
            if len(batch_texts) >= self.batch_size:
                flush()
        flush()
        if not matrices:
            raise ValueError(f"No readable tables in dataset {dataset.name}")
        matrix = np.concatenate(matrices, axis=0)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise RuntimeError("Embedding API returned a zero-norm table embedding")
        self._table_ids = ids
        self._table_matrix = matrix / norms
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                fingerprint=np.asarray(fingerprint),
                table_ids=np.asarray(ids),
                embeddings=self._table_matrix,
            )
            temporary.replace(cache_path)

    def search(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        if self._table_matrix is None:
            raise RuntimeError("build_index() must be called before search()")
        query_embedding = self._encode([query])[0]
        norm = np.linalg.norm(query_embedding)
        if norm == 0:
            raise RuntimeError("Embedding API returned a zero-norm query embedding")
        scores = self._table_matrix @ (query_embedding / norm)
        indices = np.argsort(-scores, kind="stable")
        limit = len(indices) if top_k is None else min(top_k, len(indices))
        return [ranking_item(self._table_ids[index], scores[index]) for index in indices[:limit]]

    def close(self) -> None:
        self.client = None
        self._table_matrix = None
        self._table_ids.clear()
