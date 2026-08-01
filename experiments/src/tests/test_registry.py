from pathlib import Path

import pytest

from followtable_eval.config import MODEL_REGISTRY, get_model_config
from followtable_eval.reranking import create_reranker
from followtable_eval.retrieval import create_retriever


def test_registry_has_all_final_adapters():
    expected = {
        "bm25", "sentence-transformer", "qwen", "openai", "nv-embed",
        "gritlm", "reasonir", "e5-mistral", "qwen-instruction",
        "instructor", "promptriever", "followir", "rank1", "rankzephyr",
    }
    assert {model.adapter for model in MODEL_REGISTRY.values()} == expected


def test_registry_contains_no_absolute_or_secret_values():
    for model in MODEL_REGISTRY.values():
        assert not model.source.startswith(("/", "\\"))
        assert "api_key" not in repr(model).lower()


def test_unknown_model_does_not_fall_back():
    with pytest.raises(ValueError, match="Unknown model"):
        get_model_config("not-a-model")


def test_every_registry_entry_has_a_factory_adapter():
    for model in MODEL_REGISTRY.values():
        if model.kind.value == "reranker":
            assert create_reranker(model).config is model
        else:
            assert create_retriever(model).config is model


def test_every_recommended_environment_has_a_definition():
    environment_dir = Path(__file__).parents[1] / "envs"
    available = {path.stem for path in environment_dir.glob("*.yml")}
    assert {model.recommended_env for model in MODEL_REGISTRY.values()} <= available
