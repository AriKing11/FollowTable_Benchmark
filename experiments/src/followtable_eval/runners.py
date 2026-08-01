"""End-to-end retrieval and reranking runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import ModelConfig, ModelKind
from .data import ReleasedDataset
from .reranking import create_reranker
from .results import candidate_paths, load_results, write_json_atomic
from .retrieval import create_retriever


def result_directory(
    output_root: str | Path, dataset_name: str, model_name: str, run_name: str
) -> Path:
    return Path(output_root) / dataset_name / model_name / run_name


def _safe_run_metadata(
    config: ModelConfig,
    dataset: ReleasedDataset,
    *,
    model_source_overridden: bool,
    batch_size: int,
    max_text_length: int,
    top_k: int | None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "dataset": dataset.name,
        "model_key": config.key,
        "model_name": config.name,
        "public_model_source": config.source,
        "model_source_overridden": model_source_overridden,
        "adapter": config.adapter,
        "batch_size": batch_size,
        "max_text_length": max_text_length,
        "top_k": top_k,
    }


def run_retrieval(
    config: ModelConfig,
    *,
    data_root: str | Path,
    datasets: list[str],
    output_root: str | Path,
    run_name: str = "final_version",
    model_source: str | None = None,
    batch_size: int | None = None,
    max_text_length: int = 8000,
    top_k: int | None = None,
    cache_dir: str | Path | None = None,
) -> list[Path]:
    if config.kind == ModelKind.RERANKER:
        raise ValueError(f"{config.key} cannot be used for retrieval")
    effective_batch_size = batch_size or config.batch_size
    retriever = create_retriever(
        config,
        model_source=model_source,
        batch_size=effective_batch_size,
        max_text_length=max_text_length,
        cache_dir=cache_dir,
    )
    outputs: list[Path] = []
    try:
        retriever.load_model()
        for dataset_name in datasets:
            dataset = ReleasedDataset(data_root, dataset_name)
            examples = dataset.load()
            retriever.build_index(dataset)
            results = []
            for example in examples:
                query_ranking = retriever.search(example.query, top_k=top_k)
                entry = {
                    "query": example.query,
                    "query_retrieval": {
                        "query_text": example.query,
                        "ground_truth": list(example.query_positive),
                        "ranked_results": query_ranking,
                    },
                    "instruction_retrievals": [],
                }
                for instruction in example.instructions:
                    # The final experiment concatenated the natural-language query and
                    # instruction before applying each model's standard query prompt.
                    combined_query = f"{example.query} {instruction.instruction}".strip()
                    instruction_ranking = retriever.search(combined_query, top_k=top_k)
                    entry["instruction_retrievals"].append(
                        {
                            "instruction": instruction.instruction,
                            "instruction_type": instruction.instruction_type,
                            "combined_query": combined_query,
                            "ground_truth": list(instruction.instruction_positive),
                            "ranked_results": instruction_ranking,
                        }
                    )
                results.append(entry)

            directory = result_directory(
                output_root, dataset.name, config.key, run_name
            )
            output_path = write_json_atomic(
                results, directory / "retrieval_scores.json"
            )
            write_json_atomic(
                _safe_run_metadata(
                    config,
                    dataset,
                    model_source_overridden=model_source is not None,
                    batch_size=effective_batch_size,
                    max_text_length=max_text_length,
                    top_k=top_k,
                ),
                directory / "run_config.json",
            )
            outputs.append(output_path)
    finally:
        retriever.close()
    return outputs


def run_reranking(
    config: ModelConfig,
    *,
    data_root: str | Path,
    datasets: list[str],
    pre_sort_root: str | Path,
    pre_sort_model: str,
    output_root: str | Path,
    run_name: str = "final_version",
    pre_sort_run_name: str = "final_version",
    top_n: int = 100,
    model_source: str | None = None,
    batch_size: int | None = None,
    max_text_length: int = 8000,
) -> list[Path]:
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    effective_batch_size = batch_size or config.batch_size
    reranker = create_reranker(
        config,
        model_source=model_source,
        batch_size=effective_batch_size,
        max_text_length=max_text_length,
    )
    outputs: list[Path] = []
    try:
        reranker.load_model()
        for dataset_name in datasets:
            dataset = ReleasedDataset(data_root, dataset_name)
            dataset.load()  # validate released annotations and table references
            pre_sort_path = result_directory(
                pre_sort_root, dataset.name, pre_sort_model, pre_sort_run_name
            ) / "retrieval_scores.json"
            pre_sort_results = load_results(pre_sort_path)
            results = []
            for entry in pre_sort_results:
                query_retrieval = entry.get("query_retrieval", {})
                query = query_retrieval.get("query_text", entry.get("query", ""))
                query_candidates = candidate_paths(
                    query_retrieval.get("ranked_results", []), top_n
                )
                query_ranking = reranker.rerank(query, query_candidates, dataset)
                result_entry = {
                    "query": query,
                    "query_retrieval": {
                        "query_text": query,
                        "ground_truth": query_retrieval.get("ground_truth", []),
                        "ranked_results": query_ranking,
                    },
                    "instruction_retrievals": [],
                }
                for item in entry.get("instruction_retrievals", []):
                    combined_query = item.get(
                        "combined_query", f"{query} {item.get('instruction', '')}".strip()
                    )
                    candidates = candidate_paths(item.get("ranked_results", []), top_n)
                    ranking = reranker.rerank(combined_query, candidates, dataset)
                    result_entry["instruction_retrievals"].append(
                        {
                            "instruction": item.get("instruction", ""),
                            "instruction_type": item.get("instruction_type", "unknown"),
                            "combined_query": combined_query,
                            "ground_truth": item.get("ground_truth", []),
                            "ranked_results": ranking,
                        }
                    )
                results.append(result_entry)

            directory = result_directory(
                output_root, dataset.name, config.key, run_name
            )
            output_path = write_json_atomic(
                results, directory / "retrieval_scores.json"
            )
            metadata = _safe_run_metadata(
                config,
                dataset,
                model_source_overridden=model_source is not None,
                batch_size=effective_batch_size,
                max_text_length=max_text_length,
                top_k=top_n,
            )
            metadata.update(
                {
                    "pre_sort_model": pre_sort_model,
                    "pre_sort_run_name": pre_sort_run_name,
                    "ground_truth_injection": False,
                }
            )
            write_json_atomic(metadata, directory / "run_config.json")
            outputs.append(output_path)
    finally:
        reranker.close()
    return outputs
