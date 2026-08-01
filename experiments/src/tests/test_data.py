import json

import pytest

from followtable_eval.data import DatasetValidationError, ReleasedDataset, normalize_table_id


def _write_dataset(root):
    dataset = root / "TArX"
    tables = dataset / "tables"
    tables.mkdir(parents=True)
    (tables / "a.txt").write_text("alpha", encoding="utf-8")
    (tables / "b.txt").write_text("beta", encoding="utf-8")
    annotations = [
        {
            "query": "q",
            "query_positive": ["a.txt"],
            "outs": [
                {
                    "instruction": "i",
                    "instruction_type": "1.1",
                    "query_positive": [],
                    "instruction_positive": ["b.txt"],
                    "all_tables": ["a.txt", "b.txt"],
                }
            ],
        }
    ]
    (dataset / "query_instruction.json").write_text(
        json.dumps(annotations), encoding="utf-8"
    )


def test_released_loader_uses_top_level_query_positive(tmp_path):
    _write_dataset(tmp_path)
    example = ReleasedDataset(tmp_path, "arxiv").load()[0]
    assert example.query_positive == ("a.txt",)
    assert example.instructions[0].query_positive == ()


@pytest.mark.parametrize("value", ["/private/a.txt", "../a.txt", "dir/a.txt"])
def test_table_ids_reject_paths(value):
    with pytest.raises(DatasetValidationError):
        normalize_table_id(value)


def test_missing_table_is_reported(tmp_path):
    _write_dataset(tmp_path)
    path = tmp_path / "TArX" / "query_instruction.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data[0]["query_positive"] = ["missing.txt"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="missing tables"):
        ReleasedDataset(tmp_path, "TArX").load()
