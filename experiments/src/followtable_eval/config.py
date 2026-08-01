"""Public model registry.

Only public model identifiers are stored here. Local checkpoints are supplied at
runtime with ``--model-path`` and are never serialized into result files.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class ModelKind(str, Enum):
    BM25 = "bm25"
    DENSE = "dense"
    OPENAI = "openai"
    INSTRUCTION = "instruction"
    RERANKER = "reranker"


@dataclass(frozen=True)
class ModelConfig:
    key: str
    name: str
    source: str
    kind: ModelKind
    adapter: str
    query_instruction: str = ""
    document_instruction: str = ""
    max_sequence_length: int = 4096
    batch_size: int = 4
    normalize: bool = True
    use_fp16: bool = True
    recommended_env: str = "retrieval"


_MODELS = (
    ModelConfig("bm25", "BM25", "BM25", ModelKind.BM25, "bm25"),
    ModelConfig(
        "e5-large-v2", "e5-large-v2", "intfloat/e5-large-v2",
        ModelKind.DENSE, "sentence-transformer",
    ),
    ModelConfig(
        "bge-large-en-v1.5", "bge-large-en-v1.5", "BAAI/bge-large-en-v1.5",
        ModelKind.DENSE, "sentence-transformer",
    ),
    ModelConfig(
        "qwen3-embedding-0.6b", "Qwen3-Embedding-0.6B",
        "Qwen/Qwen3-Embedding-0.6B", ModelKind.DENSE, "qwen",
        batch_size=4, recommended_env="modern",
    ),
    ModelConfig(
        "openai-v3-large", "openai-v3-large", "text-embedding-3-large",
        ModelKind.OPENAI, "openai", batch_size=50,
    ),
    ModelConfig(
        "nv-embed-v2", "NV-Embed-v2-hf", "nvidia/NV-Embed-v2",
        ModelKind.INSTRUCTION, "nv-embed",
        query_instruction=(
            "Instruct: Given a query, retrieve relevant tables that contain the "
            "information needed to answer the query.\nQuery: "
        ),
        max_sequence_length=4096, batch_size=2, recommended_env="nvembed",
    ),
    ModelConfig(
        "gritlm-7b", "GritLM-7B", "GritLM/GritLM-7B",
        ModelKind.INSTRUCTION, "gritlm",
        query_instruction=(
            "Given a query, retrieve relevant tables that contain the information "
            "needed to answer the query"
        ),
        batch_size=2,
    ),
    ModelConfig(
        "reasonir-8b", "ReasonIR-8B", "reasonir/ReasonIR-8B",
        ModelKind.INSTRUCTION, "reasonir",
        query_instruction="Retrieve tables that are relevant to the query: ",
        batch_size=2, recommended_env="modern",
    ),
    ModelConfig(
        "e5-mistral-7b-instruct", "e5-mistral-7b-instruct",
        "intfloat/e5-mistral-7b-instruct", ModelKind.INSTRUCTION, "e5-mistral",
        query_instruction="Retrieve relevant tables for the given query",
        max_sequence_length=4096, batch_size=2,
    ),
    ModelConfig(
        "qwen3-embedding-8b", "Qwen3-Embedding-8B", "Qwen/Qwen3-Embedding-8B",
        ModelKind.INSTRUCTION, "qwen-instruction",
        query_instruction=(
            "Instruct: Find tables containing information relevant to the query.\n"
            "Query: "
        ),
        batch_size=2, recommended_env="modern",
    ),
    # This separate key reproduces the instruction-run configuration of the 0.6B model.
    ModelConfig(
        "qwen3-embedding-0.6b-instruct", "Qwen3-Embedding-0.6B",
        "Qwen/Qwen3-Embedding-0.6B", ModelKind.INSTRUCTION, "qwen-instruction",
        query_instruction="Query: ", batch_size=2, recommended_env="modern",
    ),
    ModelConfig(
        "instructor-xl", "instructor-xl", "hkunlp/instructor-xl",
        ModelKind.INSTRUCTION, "instructor",
        query_instruction="Represent the query for retrieving relevant tables: ",
        document_instruction="Represent the table document for retrieval: ",
        batch_size=2, use_fp16=False, recommended_env="instructor",
    ),
    ModelConfig(
        "promptriever-llama2-7b-v1", "promptriever-llama2-7b-v1",
        "samaya-ai/promptriever-llama2-7b-v1", ModelKind.INSTRUCTION,
        "promptriever", query_instruction="query:  ",
        document_instruction="passage:  ", max_sequence_length=512, batch_size=2,
    ),
    ModelConfig(
        "followir-7b", "FollowIR-7B", "jhu-clsp/FollowIR-7B",
        ModelKind.RERANKER, "followir", batch_size=2, recommended_env="retrieval",
    ),
    ModelConfig(
        "rank1-7b", "rank1-7b", "jhu-clsp/rank1-7b",
        ModelKind.RERANKER, "rank1", batch_size=100, recommended_env="rank1",
    ),
    ModelConfig(
        "rank-zephyr-7b", "rank_zephyr_7b_v1_full",
        "castorini/rank_zephyr_7b_v1_full", ModelKind.RERANKER,
        "rankzephyr", batch_size=1, recommended_env="rankzephyr",
    ),
)

MODEL_REGISTRY: Mapping[str, ModelConfig] = {model.key: model for model in _MODELS}


def get_model_config(key: str) -> ModelConfig:
    """Return an exact registry entry; unknown models never silently fall back."""
    try:
        return MODEL_REGISTRY[key.lower()]
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{key}'. Available models: {available}") from exc


def list_model_configs(kind: ModelKind | None = None) -> list[ModelConfig]:
    models = list(MODEL_REGISTRY.values())
    return models if kind is None else [model for model in models if model.kind == kind]
