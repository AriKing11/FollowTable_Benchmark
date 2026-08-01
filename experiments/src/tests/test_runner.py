import json

from followtable_eval.config import get_model_config
from followtable_eval.runners import run_retrieval


def test_bm25_runner_writes_path_safe_results(tmp_path):
    data_root = tmp_path / "data"
    dataset = data_root / "WTR"
    tables = dataset / "tables"
    tables.mkdir(parents=True)
    (tables / "a.txt").write_text("alpha alpha", encoding="utf-8")
    (tables / "b.txt").write_text("beta", encoding="utf-8")
    (dataset / "query_instruction.json").write_text(
        json.dumps(
            [
                {
                    "query": "alpha",
                    "query_positive": ["a.txt"],
                    "outs": [
                        {
                            "instruction": "exclude beta",
                            "instruction_type": "1.1",
                            "query_positive": ["a.txt"],
                            "instruction_positive": ["a.txt"],
                            "all_tables": ["a.txt", "b.txt"],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    outputs = run_retrieval(
        get_model_config("bm25"),
        data_root=data_root,
        datasets=["WTR"],
        output_root=tmp_path / "outputs",
    )
    data = json.loads(outputs[0].read_text(encoding="utf-8"))
    paths = [item["path"] for item in data[0]["query_retrieval"]["ranked_results"]]
    assert paths == ["a.txt", "b.txt"]
    config = json.loads((outputs[0].parent / "run_config.json").read_text(encoding="utf-8"))
    assert "data_root" not in config
    assert config["public_model_source"] == "BM25"
