"""Reranker factory."""

from __future__ import annotations

from ..config import ModelConfig, ModelKind
from .adapters import FollowIRReranker, Rank1Reranker, RankZephyrReranker
from .base import BaseReranker


_ADAPTERS = {
    "followir": FollowIRReranker,
    "rank1": Rank1Reranker,
    "rankzephyr": RankZephyrReranker,
}


def create_reranker(
    config: ModelConfig,
    *,
    model_source: str | None = None,
    batch_size: int | None = None,
    max_text_length: int = 8000,
) -> BaseReranker:
    if config.kind != ModelKind.RERANKER:
        raise ValueError(f"{config.key} is not a reranker")
    try:
        adapter = _ADAPTERS[config.adapter]
    except KeyError as exc:
        raise ValueError(f"No reranker adapter registered for '{config.adapter}'") from exc
    return adapter(
        config,
        model_source=model_source,
        batch_size=batch_size,
        max_text_length=max_text_length,
    )
