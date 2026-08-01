import sys
from types import ModuleType, SimpleNamespace

from followtable_eval.config import get_model_config
from followtable_eval.reranking.adapters import RankZephyrReranker, _shutdown_vllm


def test_rankzephyr_bounds_vllm_context(monkeypatch):
    captured = {}
    vllm = ModuleType("vllm")

    def original_llm(*args, **kwargs):
        captured.update(kwargs)
        return object()

    vllm.LLM = original_llm
    listwise = ModuleType("rank_llm.rerank.listwise")

    class FakeRankListwise:
        def __init__(self, **kwargs):
            vllm.LLM(model=kwargs["model"])

    listwise.RankListwiseOSLLM = FakeRankListwise
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "rank_llm", ModuleType("rank_llm"))
    monkeypatch.setitem(sys.modules, "rank_llm.rerank", ModuleType("rank_llm.rerank"))
    monkeypatch.setitem(sys.modules, "rank_llm.rerank.listwise", listwise)

    adapter = RankZephyrReranker(get_model_config("rank-zephyr-7b"))
    adapter.load_model()
    assert captured["max_model_len"] == 4096
    assert vllm.LLM is original_llm


def test_vllm_shutdown_stops_executor_without_optional_imports():
    state = {"stopped": False}
    executor = SimpleNamespace(shutdown=lambda: state.__setitem__("stopped", True))
    llm = SimpleNamespace(llm_engine=SimpleNamespace(model_executor=executor))
    _shutdown_vllm(llm)
    assert state["stopped"] is True
