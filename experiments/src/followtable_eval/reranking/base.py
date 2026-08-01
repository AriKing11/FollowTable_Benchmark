"""Shared reranker interface."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from typing import Any, Sequence

from ..config import ModelConfig
from ..data import ReleasedDataset
from ..device import clear_cuda_cache


class BaseReranker(ABC):
    def __init__(
        self,
        config: ModelConfig,
        *,
        model_source: str | None = None,
        batch_size: int | None = None,
        max_text_length: int = 8000,
    ):
        self.config = config
        self.model_source = model_source or config.source
        self.batch_size = batch_size or config.batch_size
        self.max_text_length = max_text_length
        self.model: Any = None
        self.tokenizer: Any = None

    @abstractmethod
    def load_model(self) -> None:
        pass

    @abstractmethod
    def rerank(
        self, query: str, table_ids: Sequence[str], dataset: ReleasedDataset
    ) -> list[dict[str, Any]]:
        pass

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        clear_cuda_cache()
