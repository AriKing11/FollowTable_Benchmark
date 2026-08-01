from types import SimpleNamespace

import pytest

from followtable_eval.config import get_model_config
from followtable_eval.reranking.adapters import Rank1Reranker


def test_rank1_probability_and_prompt_match_final_inference_contract():
    adapter = Rank1Reranker(get_model_config("rank1-7b"))
    adapter.true_token = 1
    adapter.false_token = 2
    logprobs = {
        1: SimpleNamespace(logprob=-0.2),
        2: SimpleNamespace(logprob=-1.2),
    }
    assert adapter._probability(logprobs) == pytest.approx(0.7310585786)
    prompt = adapter._prompt("query", "passage")
    assert "Query: query" in prompt
    assert "Passage: passage" in prompt
    assert prompt.endswith("<think>")


def test_rank1_close_drops_sampling_parameters():
    adapter = Rank1Reranker(get_model_config("rank1-7b"))
    adapter.sampling_params = object()
    adapter.close()
    assert adapter.sampling_params is None
    assert adapter.model is None
