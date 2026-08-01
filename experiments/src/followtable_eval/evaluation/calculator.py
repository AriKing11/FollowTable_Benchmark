"""Aggregate retrieval metrics and write final experiment reports."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..results import load_results, write_json_atomic
from .metrics import (
    ioa_at_k,
    mrr,
    ndcg_at_k,
    normalize_instruction_type,
    normalized_group_wrd,
    precision_at_k,
    proportional_mrr,
    rank_of,
    recall_at_k,
    top_k_labels,
)


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return float(statistics.fmean(materialized)) if materialized else None


def _round_optional(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


class MetricsCalculator:
    def __init__(self, k_values: list[int] | None = None):
        self.k_values = k_values or [10, 50, 100]
        if any(k <= 0 for k in self.k_values):
            raise ValueError("All k values must be positive")

    @staticmethod
    def _paths(ranked_results: list[dict[str, Any]]) -> list[str]:
        return [item["path"] for item in ranked_results]

    def retrieval_metrics(
        self, ranked_results: list[dict[str, Any]], ground_truth: list[str]
    ) -> dict[str, float]:
        ranked = self._paths(ranked_results)
        metrics = {"mrr": mrr(ranked, ground_truth)}
        for k in self.k_values:
            metrics[f"recall@{k}"] = recall_at_k(ranked, ground_truth, k)
            metrics[f"precision@{k}"] = precision_at_k(ranked, ground_truth, k)
            metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, ground_truth, k)
        return metrics

    def instruction_metrics(
        self,
        ranked_results: list[dict[str, Any]],
        instruction_gt: list[str],
        query_gt: list[str],
        query_ranked_results: list[dict[str, Any]],
    ) -> dict[str, float]:
        ranked = self._paths(ranked_results)
        query_ranked = self._paths(query_ranked_results)
        instruction_set = set(instruction_gt)
        violating_set = set(query_gt) - instruction_set
        labels = {
            table_id: 1 if table_id in instruction_set else -1 if table_id in violating_set else 0
            for table_id in set(ranked) | set(query_ranked)
        }
        metrics = {
            f"ioa@{k}": ioa_at_k(ranked, instruction_gt, query_gt, k)
            for k in self.k_values
        }
        group_nwrd = normalized_group_wrd(query_ranked, ranked, labels)
        if group_nwrd is not None:
            metrics["group_nwrd"] = group_nwrd
        metrics["neg_count_top10"] = float(
            sum(table_id in violating_set for table_id in ranked[:10])
        )
        return metrics

    @staticmethod
    def calculate_p_mrr(
        query_ranked_results: list[dict[str, Any]],
        instruction_ranked_results: list[dict[str, Any]],
        query_gt: list[str],
        instruction_gt: list[str],
    ) -> float | None:
        if not query_ranked_results or not instruction_ranked_results:
            return None
        query_ranked = [item["path"] for item in query_ranked_results]
        instruction_ranked = [item["path"] for item in instruction_ranked_results]
        changed = set(query_gt) - set(instruction_gt)
        if not changed:
            return None
        return _mean(
            proportional_mrr(
                rank_of(query_ranked, table_id), rank_of(instruction_ranked, table_id)
            )
            for table_id in changed
        )

    @staticmethod
    def _aggregate(metrics: list[dict[str, Any]]) -> dict[str, float]:
        if not metrics:
            return {}
        numeric_keys = sorted(
            {
                key
                for item in metrics
                for key, value in item.items()
                if key != "num_ground_truth" and isinstance(value, (int, float))
            }
        )
        output = {}
        for key in numeric_keys:
            values = [
                float(item[key])
                for item in metrics
                if isinstance(item.get(key), (int, float))
            ]
            if values:
                output[key] = round(statistics.fmean(values), 4)
        gt_counts = [float(item.get("num_ground_truth", 0)) for item in metrics]
        output["avg_ground_truth_count"] = round(statistics.fmean(gt_counts), 2)
        return output

    def run(
        self,
        input_path: str | Path,
        output_dir: str | Path,
        *,
        write_confused_cases: bool = True,
    ) -> dict[str, Any]:
        data = load_results(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        query_metrics: list[dict[str, Any]] = []
        instruction_metrics: list[dict[str, Any]] = []
        detailed_results = []
        relevance_data = []
        confused_cases = []

        p_mrr_per_query: list[float] = []
        group_nwrd_values: list[float] = []
        negative_counts: list[float] = []
        robustness = {k: [] for k in self.k_values}
        ioa = {k: [] for k in self.k_values}

        type_metrics: dict[str, list[dict[str, Any]]] = defaultdict(list)
        type_query_metrics: dict[str, list[dict[str, Any]]] = defaultdict(list)
        type_p_mrr: dict[str, list[float]] = defaultdict(list)
        type_group_nwrd: dict[str, list[float]] = defaultdict(list)
        type_negative_counts: dict[str, list[float]] = defaultdict(list)
        type_robustness = defaultdict(lambda: {k: [] for k in self.k_values})
        type_ioa = defaultdict(lambda: {k: [] for k in self.k_values})

        for entry in data:
            query = entry["query"]
            query_retrieval = entry.get("query_retrieval", {})
            query_gt = query_retrieval.get("ground_truth", [])
            query_ranked = query_retrieval.get("ranked_results", [])
            query_result = None
            if query_ranked and query_gt:
                query_result = self.retrieval_metrics(query_ranked, query_gt)
                query_result["num_ground_truth"] = len(query_gt)
                query_metrics.append(query_result)

            instructions = entry.get("instruction_retrievals", [])
            instruction_types = {
                normalize_instruction_type(item.get("instruction_type", "unknown"))
                for item in instructions
            }
            if query_result is not None:
                for instruction_type in instruction_types:
                    type_query_metrics[instruction_type].append(query_result)

            entry_instruction_metrics: list[dict[str, Any]] = []
            entry_type_metrics: dict[str, list[dict[str, Any]]] = defaultdict(list)
            entry_p_mrr: list[float] = []
            relevance_entry = {"query": query, "instructions": []}

            detail = {
                "query": query,
                "query_metrics": query_result,
                "instruction_metrics": [],
                "p_mrr": None,
            }
            for item in instructions:
                instruction_gt = item.get("ground_truth", [])
                instruction_ranked = item.get("ranked_results", [])
                instruction_type = normalize_instruction_type(
                    item.get("instruction_type", "unknown")
                )
                instruction_text = item.get("instruction", "")
                if not instruction_ranked or not instruction_gt:
                    continue

                result = self.retrieval_metrics(instruction_ranked, instruction_gt)
                result.update(
                    {
                        "num_ground_truth": len(instruction_gt),
                        "instruction": instruction_text,
                        "instruction_type": instruction_type,
                    }
                )
                if query_ranked and query_gt:
                    extras = self.instruction_metrics(
                        instruction_ranked, instruction_gt, query_gt, query_ranked
                    )
                    result.update(extras)
                    for k in self.k_values:
                        value = extras[f"ioa@{k}"]
                        ioa[k].append(value)
                        type_ioa[instruction_type][k].append(value)
                    if "group_nwrd" in extras:
                        group_nwrd_values.append(extras["group_nwrd"])
                        type_group_nwrd[instruction_type].append(extras["group_nwrd"])
                    negative_counts.append(extras["neg_count_top10"])
                    type_negative_counts[instruction_type].append(
                        extras["neg_count_top10"]
                    )

                    p_mrr = self.calculate_p_mrr(
                        query_ranked, instruction_ranked, query_gt, instruction_gt
                    )
                    if p_mrr is not None:
                        entry_p_mrr.append(p_mrr)
                        type_p_mrr[instruction_type].append(p_mrr)
                    relevance_entry["instructions"].append(
                        {
                            "instruction": instruction_text,
                            "instruction_type": instruction_type,
                            "top_10_labels": top_k_labels(
                                self._paths(instruction_ranked), instruction_gt, query_gt
                            ),
                        }
                    )

                instruction_metrics.append(result)
                entry_instruction_metrics.append(result)
                entry_type_metrics[instruction_type].append(result)
                type_metrics[instruction_type].append(result)
                detail["instruction_metrics"].append(result)

                if write_confused_cases and query_result is not None:
                    for k in self.k_values:
                        key = f"ndcg@{k}"
                        if result.get(key, 0) > query_result.get(key, 0):
                            confused_cases.append(
                                {
                                    "k": k,
                                    "query": query,
                                    "query_ndcg@k": query_result.get(key, 0),
                                    "instruction": instruction_text,
                                    "instruction_type": instruction_type,
                                    "instruction_ndcg@k": result.get(key, 0),
                                }
                            )

            if entry_p_mrr:
                detail["p_mrr"] = statistics.fmean(entry_p_mrr)
                p_mrr_per_query.append(detail["p_mrr"])
            if relevance_entry["instructions"]:
                relevance_data.append(relevance_entry)
            if entry_instruction_metrics:
                for k in self.k_values:
                    robustness[k].append(
                        min(item[f"ndcg@{k}"] for item in entry_instruction_metrics)
                    )
            for instruction_type, values in entry_type_metrics.items():
                for k in self.k_values:
                    type_robustness[instruction_type][k].append(
                        min(item[f"ndcg@{k}"] for item in values)
                    )
            detailed_results.append(detail)

        query_aggregate = self._aggregate(query_metrics)
        instruction_aggregate = self._aggregate(instruction_metrics)
        query_avg_gt = query_aggregate.pop("avg_ground_truth_count", 0)
        instruction_avg_gt = instruction_aggregate.pop("avg_ground_truth_count", 0)

        type_summary: dict[str, Any] = {}
        for instruction_type in sorted(type_metrics):
            aggregate = self._aggregate(type_metrics[instruction_type])
            avg_gt = aggregate.pop("avg_ground_truth_count", 0)
            type_summary[instruction_type] = {
                "count": len(type_metrics[instruction_type]),
                "avg_ground_truth_count": avg_gt,
                "mean_metrics": aggregate,
                "p_mrr": _round_optional(_mean(type_p_mrr[instruction_type])),
                "group_nwrd": _round_optional(_mean(type_group_nwrd[instruction_type])),
                "avg_neg_count_top10": _round_optional(
                    _mean(type_negative_counts[instruction_type]), 2
                ),
                "robustness_metrics": {
                    f"robustness@{k}": round(statistics.fmean(values), 4)
                    for k, values in type_robustness[instruction_type].items()
                    if values
                },
                "ioa_metrics": {
                    f"ioa@{k}": round(statistics.fmean(values), 4)
                    for k, values in type_ioa[instruction_type].items()
                    if values
                },
            }
            if type_query_metrics[instruction_type]:
                query_type_aggregate = self._aggregate(type_query_metrics[instruction_type])
                query_type_avg_gt = query_type_aggregate.pop("avg_ground_truth_count", 0)
                type_summary[f"query_{instruction_type}"] = {
                    "count": len(type_query_metrics[instruction_type]),
                    "avg_ground_truth_count": query_type_avg_gt,
                    "mean_metrics": query_type_aggregate,
                    "p_mrr": None,
                    "group_nwrd": None,
                    "avg_neg_count_top10": None,
                    "robustness_metrics": {},
                    "ioa_metrics": {},
                }

        summary = {
            "k_values": self.k_values,
            "query_retrieval": {
                "count": len(query_metrics),
                "avg_ground_truth_count": query_avg_gt,
                "mean_metrics": query_aggregate,
            },
            "instruction_retrieval": {
                "count": len(instruction_metrics),
                "avg_ground_truth_count": instruction_avg_gt,
                "mean_metrics": instruction_aggregate,
                "p_mrr": _round_optional(_mean(p_mrr_per_query)),
                "group_nwrd": _round_optional(_mean(group_nwrd_values)),
                "avg_neg_count_top10": _round_optional(_mean(negative_counts), 2),
                "robustness_metrics": {
                    f"robustness@{k}": round(statistics.fmean(values), 4)
                    for k, values in robustness.items()
                    if values
                },
                "ioa_metrics": {
                    f"ioa@{k}": round(statistics.fmean(values), 4)
                    for k, values in ioa.items()
                    if values
                },
            },
            "instruction_retrieval_by_type": type_summary,
        }
        combined = {"summary": summary, "detailed_results": detailed_results}
        write_json_atomic(combined, output_dir / "metrics.json")
        write_json_atomic(relevance_data, output_dir / "relevance_labels.json")
        self._write_report(output_dir / "metrics_report.txt", summary)
        self._write_type_csv(output_dir / "metrics_by_type.csv", type_summary)
        if write_confused_cases and confused_cases:
            write_json_atomic(
                {
                    "description": "Cases where instruction NDCG exceeds query NDCG",
                    "total_count": len(confused_cases),
                    "cases": confused_cases,
                },
                output_dir / "confused_cases.json",
            )
        return combined

    def _write_report(self, path: Path, summary: dict[str, Any]) -> None:
        lines = ["TABLE RETRIEVAL EVALUATION REPORT", f"K values: {self.k_values}", ""]
        for label, key in (
            ("Query Retrieval", "query_retrieval"),
            ("Query+Instruction Retrieval", "instruction_retrieval"),
        ):
            section = summary[key]
            lines.extend(
                [
                    label,
                    f"Count: {section['count']}",
                    f"Average ground truth count: {section['avg_ground_truth_count']}",
                ]
            )
            for name, value in section.get("mean_metrics", {}).items():
                lines.append(f"{name}: {value:.4f}")
            for name in ("p_mrr", "group_nwrd", "avg_neg_count_top10"):
                if section.get(name) is not None:
                    lines.append(f"{name}: {section[name]:.4f}")
            lines.append("")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_type_csv(self, path: Path, type_summary: dict[str, Any]) -> None:
        headers = [
            "instruction_type", "count", "avg_gt", "mrr", "p_mrr",
            "group_nwrd", "avg_neg_top10",
        ]
        for k in self.k_values:
            headers.extend(
                [
                    f"recall@{k}", f"precision@{k}", f"ndcg@{k}",
                    f"ioa@{k}", f"robustness@{k}",
                ]
            )
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            for instruction_type in sorted(type_summary):
                section = type_summary[instruction_type]
                metrics = section.get("mean_metrics", {})
                row: list[Any] = [
                    instruction_type,
                    section.get("count", 0),
                    section.get("avg_ground_truth_count", 0),
                    metrics.get("mrr", ""),
                    section.get("p_mrr") if section.get("p_mrr") is not None else "",
                    section.get("group_nwrd")
                    if section.get("group_nwrd") is not None
                    else "",
                    section.get("avg_neg_count_top10")
                    if section.get("avg_neg_count_top10") is not None
                    else "",
                ]
                for k in self.k_values:
                    row.extend(
                        [
                            metrics.get(f"recall@{k}", ""),
                            metrics.get(f"precision@{k}", ""),
                            metrics.get(f"ndcg@{k}", ""),
                            section.get("ioa_metrics", {}).get(f"ioa@{k}", ""),
                            section.get("robustness_metrics", {}).get(
                                f"robustness@{k}", ""
                            ),
                        ]
                    )
                writer.writerow(row)
