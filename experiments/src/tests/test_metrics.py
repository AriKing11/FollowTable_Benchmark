import json
from pathlib import Path

import pytest

from followtable_eval.evaluation import MetricsCalculator
from followtable_eval.evaluation.metrics import normalized_group_wrd


FIXTURE = Path(__file__).parent / "fixtures" / "retrieval_scores.json"


def test_metrics_emit_group_nwrd_only(tmp_path):
    output = MetricsCalculator([1, 4]).run(FIXTURE, tmp_path)
    instruction_summary = output["summary"]["instruction_retrieval"]
    assert set(instruction_summary) == {
        "count",
        "avg_ground_truth_count",
        "mean_metrics",
        "p_mrr",
        "group_nwrd",
        "avg_neg_count_top10",
        "robustness_metrics",
        "ioa_metrics",
    }
    assert instruction_summary["group_nwrd"] is not None
    assert "2.3" in output["summary"]["instruction_retrieval_by_type"]
    persisted = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert persisted == output


def test_group_nwrd_rewards_moving_compliant_up_and_violating_down():
    query = ["bad", "neutral", "good"]
    instruction = ["good", "neutral", "bad"]
    assert normalized_group_wrd(query, instruction, {"good": 1, "bad": -1}) == pytest.approx(1.0)
