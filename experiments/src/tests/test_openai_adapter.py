from types import SimpleNamespace

from followtable_eval.config import get_model_config
from followtable_eval.retrieval import create_retriever


def test_openai_adapter_uses_runtime_model_override():
    calls = []

    class Embeddings:
        def create(self, *, model, input):
            calls.append((model, input))
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in input]
            )

    adapter = create_retriever(
        get_model_config("openai-v3-large"), model_source="runtime-embedding-model"
    )
    adapter.client = SimpleNamespace(embeddings=Embeddings())
    vectors = adapter._encode(["query", "document"])
    assert vectors.shape == (2, 2)
    assert calls == [("runtime-embedding-model", ["query", "document"])]
