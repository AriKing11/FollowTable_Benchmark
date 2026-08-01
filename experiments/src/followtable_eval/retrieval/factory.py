"""Retriever factory backed by exact registry adapters."""

from __future__ import annotations

from pathlib import Path

from ..config import ModelConfig, ModelKind
from .base import BaseRetriever
from .bm25 import BM25Retriever
from .dense import QwenDenseRetriever, SentenceTransformerRetriever
from .instruction import (
    E5MistralRetriever,
    GritLMRetriever,
    InstructorXLRetriever,
    NVEmbedRetriever,
    PromptrieverRetriever,
    QwenInstructionRetriever,
    ReasonIRRetriever,
)
from .openai import OpenAIEmbeddingRetriever


_ADAPTERS = {
    "bm25": BM25Retriever,
    "sentence-transformer": SentenceTransformerRetriever,
    "qwen": QwenDenseRetriever,
    "openai": OpenAIEmbeddingRetriever,
    "nv-embed": NVEmbedRetriever,
    "gritlm": GritLMRetriever,
    "reasonir": ReasonIRRetriever,
    "e5-mistral": E5MistralRetriever,
    "qwen-instruction": QwenInstructionRetriever,
    "instructor": InstructorXLRetriever,
    "promptriever": PromptrieverRetriever,
}


def create_retriever(
    config: ModelConfig,
    *,
    model_source: str | None = None,
    batch_size: int | None = None,
    max_text_length: int = 8000,
    cache_dir: str | Path | None = None,
) -> BaseRetriever:
    if config.kind == ModelKind.RERANKER:
        raise ValueError(f"{config.key} is a reranker, not a retriever")
    try:
        adapter = _ADAPTERS[config.adapter]
    except KeyError as exc:
        raise ValueError(f"No retriever adapter registered for '{config.adapter}'") from exc
    return adapter(
        config,
        model_source=model_source,
        batch_size=batch_size,
        max_text_length=max_text_length,
        cache_dir=cache_dir,
    )
