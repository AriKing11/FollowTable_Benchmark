"""Shared retriever interfaces and dense index implementation."""

from __future__ import annotations

import gc
import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

from ..config import ModelConfig
from ..data import ReleasedDataset
from ..device import clear_cuda_cache
from ..results import ranking_item


class BaseRetriever(ABC):
    def __init__(
        self,
        config: ModelConfig,
        *,
        model_source: str | None = None,
        batch_size: int | None = None,
        max_text_length: int = 8000,
        cache_dir: str | Path | None = None,
    ):
        self.config = config
        self.model_source = model_source or config.source
        self.batch_size = batch_size or config.batch_size
        self.max_text_length = max_text_length
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def load_model(self) -> None:
        """Load model resources. CPU-only retrievers may leave this as a no-op."""

    @abstractmethod
    def build_index(self, dataset: ReleasedDataset) -> None:
        pass

    @abstractmethod
    def search(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        pass

    def close(self) -> None:
        clear_cuda_cache()


class DenseRetrieverBase(BaseRetriever):
    """A shared deterministic cosine-similarity index for dense retrievers."""

    score_scale = 1.0
    embeddings_are_normalized = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model: Any = None
        self.tokenizer: Any = None
        self._table_ids: list[str] = []
        self._table_matrix: Any = None

    @abstractmethod
    def encode_queries(self, texts: Sequence[str]):
        pass

    @abstractmethod
    def encode_documents(self, texts: Sequence[str]):
        pass

    def _fingerprint(self, dataset: ReleasedDataset) -> str:
        records = []
        for table_id in dataset.table_ids:
            stat = dataset.table_path(table_id).stat()
            records.append((table_id, stat.st_size, stat.st_mtime_ns))
        payload = {
            "schema": 1,
            "dataset": dataset.name,
            "model": self.config.key,
            "source_fingerprint": hashlib.sha256(self.model_source.encode()).hexdigest(),
            "adapter": self.config.adapter,
            "max_text_length": self.max_text_length,
            "tables": records,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _cache_path(self, dataset: ReleasedDataset) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / dataset.name / self.config.key / "table_embeddings.pt"

    def _load_cached_index(self, path: Path, fingerprint: str) -> bool:
        if not path.is_file():
            return False
        import torch

        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, ValueError, TypeError):
            return False
        if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
            return False
        table_ids = payload.get("table_ids")
        embeddings = payload.get("embeddings")
        if not isinstance(table_ids, list) or embeddings is None:
            return False
        self._table_ids = table_ids
        self._table_matrix = embeddings.float().cpu()
        return True

    def _save_cached_index(self, path: Path, fingerprint: str) -> None:
        import torch

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "fingerprint": fingerprint,
                "table_ids": self._table_ids,
                "embeddings": self._table_matrix.cpu(),
            },
            temporary,
        )
        temporary.replace(path)

    def build_index(self, dataset: ReleasedDataset) -> None:
        import torch

        fingerprint = self._fingerprint(dataset)
        cache_path = self._cache_path(dataset)
        if cache_path is not None and self._load_cached_index(cache_path, fingerprint):
            return

        table_ids: list[str] = []
        chunks = []
        current_ids: list[str] = []
        current_texts: list[str] = []

        def flush() -> None:
            if not current_texts:
                return
            embeddings = self.encode_documents(current_texts).detach().float().cpu()
            chunks.append(embeddings)
            table_ids.extend(current_ids)
            current_ids.clear()
            current_texts.clear()

        for table_id, text in dataset.iter_table_texts():
            if not text.strip():
                continue
            current_ids.append(table_id)
            current_texts.append(text[: self.max_text_length])
            if len(current_texts) >= self.batch_size:
                flush()
        flush()
        if not chunks:
            raise ValueError(f"No readable tables in dataset {dataset.name}")

        matrix = torch.cat(chunks, dim=0)
        matrix = torch.nn.functional.normalize(matrix, p=2, dim=1)
        self._table_ids = table_ids
        self._table_matrix = matrix.contiguous()
        if cache_path is not None:
            self._save_cached_index(cache_path, fingerprint)

    def search(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        import torch

        if self._table_matrix is None or not self._table_ids:
            raise RuntimeError("build_index() must be called before search()")
        query_embedding = self.encode_queries([query]).detach().float().cpu()
        query_embedding = torch.nn.functional.normalize(query_embedding, p=2, dim=1)
        scores = torch.mm(query_embedding, self._table_matrix.T)[0] * self.score_scale
        limit = len(self._table_ids) if top_k is None else min(top_k, len(self._table_ids))
        # stable=True plus sorted table IDs makes tie handling reproducible.
        indices = torch.argsort(scores, descending=True, stable=True)[:limit].tolist()
        return [ranking_item(self._table_ids[index], scores[index].item()) for index in indices]

    def close(self) -> None:
        self._table_matrix = None
        self._table_ids.clear()
        if self.model is not None:
            try:
                self.model.cpu()
            except (AttributeError, RuntimeError):
                pass
            self.model = None
        self.tokenizer = None
        gc.collect()
        super().close()


def sentence_transformer_kwargs(use_fp16: bool) -> dict[str, Any]:
    if not use_fp16:
        return {}
    import torch

    return {"torch_dtype": torch.float16}
