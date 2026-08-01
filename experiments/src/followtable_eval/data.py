"""Load the released FollowTable data without private preprocessing artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


DATASET_ALIASES = {
    "tarx": "TArX",
    "arxiv": "TArX",
    "industr": "IndusTR",
    "industry": "IndusTR",
    "wqt": "WQT",
    "wtr": "WTR",
}


class DatasetValidationError(ValueError):
    """Raised when released data does not satisfy the public schema."""


def canonical_dataset_name(name: str) -> str:
    try:
        return DATASET_ALIASES[name.lower()]
    except KeyError as exc:
        valid = ", ".join(sorted(set(DATASET_ALIASES.values())))
        raise DatasetValidationError(f"Unknown dataset '{name}'. Expected one of: {valid}") from exc


def normalize_table_id(value: str) -> str:
    """Validate and normalize a released table identifier.

    Absolute paths and traversal components are rejected so they cannot leak into
    public result files or escape the selected dataset directory.
    """
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"Invalid table identifier: {value!r}")
    normalized = value.replace("\\", "/").strip()
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise DatasetValidationError(f"Unsafe table identifier: {value!r}")
    if len(path.parts) != 1:
        raise DatasetValidationError(
            f"Released table identifiers must be filenames, got: {value!r}"
        )
    return path.name


def _normalize_id_list(values: Any, field: str) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list):
        raise DatasetValidationError(f"'{field}' must be a list")
    return list(dict.fromkeys(normalize_table_id(value) for value in values))


@dataclass(frozen=True)
class InstructionExample:
    instruction: str
    instruction_type: str
    query_positive: tuple[str, ...]
    instruction_positive: tuple[str, ...]
    all_tables: tuple[str, ...]


@dataclass(frozen=True)
class QueryExample:
    query: str
    query_positive: tuple[str, ...]
    instructions: tuple[InstructionExample, ...]


class ReleasedDataset:
    """A validated released dataset and its table store."""

    def __init__(self, data_root: str | Path, name: str, *, validate_files: bool = True):
        self.name = canonical_dataset_name(name)
        self.data_root = Path(data_root).expanduser().resolve()
        self.dataset_dir = self.data_root / self.name
        self.tables_dir = self.dataset_dir / "tables"
        self.annotation_path = self.dataset_dir / "query_instruction.json"
        self.validate_files = validate_files
        self._table_ids: tuple[str, ...] | None = None

    @property
    def table_ids(self) -> tuple[str, ...]:
        if self._table_ids is None:
            if not self.tables_dir.is_dir():
                raise FileNotFoundError(f"Table directory not found: {self.tables_dir}")
            ids = sorted(path.name for path in self.tables_dir.iterdir() if path.is_file())
            if not ids:
                raise DatasetValidationError(f"No tables found in {self.tables_dir}")
            self._table_ids = tuple(ids)
        return self._table_ids

    def table_path(self, table_id: str) -> Path:
        return self.tables_dir / normalize_table_id(table_id)

    def read_table(self, table_id: str) -> str:
        path = self.table_path(table_id)
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise OSError(f"Unable to read released table '{table_id}'") from exc

    def load(self) -> list[QueryExample]:
        if not self.annotation_path.is_file():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_path}")
        with self.annotation_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, list):
            raise DatasetValidationError("query_instruction.json must contain a JSON list")

        known_tables = set(self.table_ids) if self.validate_files else None
        examples: list[QueryExample] = []
        for entry_index, entry in enumerate(raw):
            if not isinstance(entry, dict):
                raise DatasetValidationError(f"Entry {entry_index} must be an object")
            query = entry.get("query")
            if not isinstance(query, str) or not query.strip():
                raise DatasetValidationError(f"Entry {entry_index} has an invalid query")

            # The released top-level field is authoritative. One TArX entry has no
            # per-instruction query_positive values, so reconstructing a union is wrong.
            query_positive = _normalize_id_list(
                entry.get("query_positive", []), f"entry[{entry_index}].query_positive"
            )
            instructions: list[InstructionExample] = []
            outs = entry.get("outs", [])
            if not isinstance(outs, list):
                raise DatasetValidationError(f"Entry {entry_index} 'outs' must be a list")
            for out_index, out in enumerate(outs):
                if not isinstance(out, dict) or out.get("valid", 1) != 1:
                    continue
                instruction = out.get("instruction", "")
                if not isinstance(instruction, str) or not instruction.strip():
                    raise DatasetValidationError(
                        f"Entry {entry_index} instruction {out_index} is invalid"
                    )
                instruction_positive = _normalize_id_list(
                    out.get("instruction_positive", []), "instruction_positive"
                )
                all_tables = _normalize_id_list(out.get("all_tables", []), "all_tables")
                instructions.append(
                    InstructionExample(
                        instruction=instruction,
                        instruction_type=str(out.get("instruction_type", "unknown")),
                        query_positive=tuple(
                            _normalize_id_list(out.get("query_positive", []), "query_positive")
                        ),
                        instruction_positive=tuple(instruction_positive),
                        all_tables=tuple(all_tables),
                    )
                )

            referenced = set(query_positive)
            for item in instructions:
                referenced.update(item.query_positive)
                referenced.update(item.instruction_positive)
                referenced.update(item.all_tables)
            if known_tables is not None:
                missing = sorted(referenced - known_tables)
                if missing:
                    preview = ", ".join(missing[:5])
                    raise DatasetValidationError(
                        f"{self.name} references {len(missing)} missing tables: {preview}"
                    )

            examples.append(
                QueryExample(
                    query=query.strip(),
                    query_positive=tuple(query_positive),
                    instructions=tuple(instructions),
                )
            )
        return examples

    def iter_table_texts(self, table_ids: Iterable[str] | None = None):
        for table_id in table_ids or self.table_ids:
            yield table_id, self.read_table(table_id)
