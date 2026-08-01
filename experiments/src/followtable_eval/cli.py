"""Command-line interface for FollowTable evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ModelKind, get_model_config, list_model_configs
from .data import ReleasedDataset
from .device import configure_cuda


def _add_shared_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", nargs="+", required=True, help="Registry model keys")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-name", default="final_version")
    parser.add_argument(
        "--model-source",
        "--model-path",
        dest="model_source",
        help="Runtime checkpoint path or model ID override; only valid with one model",
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-text-length", type=int, default=8000)
    parser.add_argument("--gpu", default=None, help="Physical GPU index, auto, or cpu")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="followtable-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-models", help="List public model registry entries")

    validate = subparsers.add_parser("validate-data", help="Validate released datasets")
    validate.add_argument("--data-root", type=Path, required=True)
    validate.add_argument("--datasets", nargs="+", required=True)

    retrieve = subparsers.add_parser("retrieve", help="Run retrieval experiments")
    _add_shared_run_arguments(retrieve)
    retrieve.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Ranking depth; 0 saves the full ranking required for exact Group-NWRD",
    )
    retrieve.add_argument("--cache-dir", type=Path)

    rerank = subparsers.add_parser("rerank", help="Rerank a real pre-sort top-N pool")
    _add_shared_run_arguments(rerank)
    rerank.add_argument("--pre-sort-root", type=Path, required=True)
    rerank.add_argument("--pre-sort-model", default="qwen3-embedding-0.6b-instruct")
    rerank.add_argument("--pre-sort-run-name", default="final_version")
    rerank.add_argument("--top-n", type=int, default=100)

    metrics = subparsers.add_parser("metrics", help="Calculate metrics for one result file")
    metrics.add_argument("--input", type=Path, required=True)
    metrics.add_argument("--output-dir", type=Path)
    metrics.add_argument("--k-values", nargs="+", type=int, default=[10, 50, 100])
    metrics.add_argument("--no-confused-cases", action="store_true")
    return parser


def _validate_model_source_argument(args: argparse.Namespace) -> None:
    if getattr(args, "model_source", None) and len(args.models) != 1:
        raise ValueError("--model-source can only be used with exactly one model")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-models":
        rows = [
            {
                "key": model.key,
                "name": model.name,
                "kind": model.kind.value,
                "source": model.source,
                "recommended_env": model.recommended_env,
            }
            for model in list_model_configs()
        ]
        print(json.dumps(rows, indent=2))
        return 0

    if args.command == "validate-data":
        for name in args.datasets:
            dataset = ReleasedDataset(args.data_root, name)
            examples = dataset.load()
            print(
                f"{dataset.name}: {len(examples)} queries, "
                f"{len(dataset.table_ids)} tables"
            )
        return 0

    if args.command == "metrics":
        from .evaluation import MetricsCalculator

        output_dir = args.output_dir or args.input.parent / "retrieval_metrics"
        MetricsCalculator(args.k_values).run(
            args.input,
            output_dir,
            write_confused_cases=not args.no_confused_cases,
        )
        print(output_dir)
        return 0

    _validate_model_source_argument(args)
    configure_cuda(args.gpu)

    if args.command == "retrieve":
        from .runners import run_retrieval

        top_k = None if args.top_k == 0 else args.top_k
        if args.top_k < 0:
            raise ValueError("--top-k must be non-negative")
        for model_key in args.models:
            config = get_model_config(model_key)
            outputs = run_retrieval(
                config,
                data_root=args.data_root,
                datasets=args.datasets,
                output_root=args.output_root,
                run_name=args.run_name,
                model_source=args.model_source,
                batch_size=args.batch_size,
                max_text_length=args.max_text_length,
                top_k=top_k,
                cache_dir=args.cache_dir,
            )
            for output in outputs:
                print(output)
        return 0

    if args.command == "rerank":
        from .runners import run_reranking

        for model_key in args.models:
            config = get_model_config(model_key)
            outputs = run_reranking(
                config,
                data_root=args.data_root,
                datasets=args.datasets,
                pre_sort_root=args.pre_sort_root,
                pre_sort_model=args.pre_sort_model,
                output_root=args.output_root,
                run_name=args.run_name,
                pre_sort_run_name=args.pre_sort_run_name,
                top_n=args.top_n,
                model_source=args.model_source,
                batch_size=args.batch_size,
                max_text_length=args.max_text_length,
            )
            for output in outputs:
                print(output)
        return 0

    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
