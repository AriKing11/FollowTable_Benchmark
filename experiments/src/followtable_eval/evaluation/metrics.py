"""Pure metric functions matching the final experiment definitions."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


def normalize_instruction_type(instruction_type: str) -> str:
    return "2.3" if instruction_type in {"2.3.1", "2.3.2", "2.3.3"} else instruction_type


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(set(ranked[:k]) & relevant_set) / len(relevant_set)


def precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / k


def ndcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    dcg = sum(
        1.0 / math.log2(index + 2)
        for index, table_id in enumerate(ranked[:k])
        if table_id in relevant_set
    )
    idcg = sum(1.0 / math.log2(index + 2) for index in range(min(len(relevant_set), k)))
    return dcg / idcg if idcg else 0.0


def mrr(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    for index, table_id in enumerate(ranked, start=1):
        if table_id in relevant_set:
            return 1.0 / index
    return 0.0


def rank_of(ranked: Sequence[str], table_id: str) -> int:
    try:
        return ranked.index(table_id) + 1
    except ValueError:
        return len(ranked) + 1


def proportional_mrr(rank_original: int, rank_instruction: int) -> float:
    if rank_original <= 0 or rank_instruction <= 0:
        return 0.0
    mrr_original = 1.0 / rank_original
    mrr_instruction = 1.0 / rank_instruction
    if rank_original > rank_instruction:
        return mrr_original / mrr_instruction - 1
    return 1 - mrr_instruction / mrr_original


def ioa_at_k(
    ranked: Sequence[str], instruction_gt: Iterable[str], query_gt: Iterable[str], k: int
) -> float:
    instruction_set = set(instruction_gt)
    violating_set = set(query_gt) - instruction_set
    compliant_ranks: list[int] = []
    violating_ranks: list[int] = []
    for rank, table_id in enumerate(ranked[:k], start=1):
        if table_id in instruction_set:
            compliant_ranks.append(rank)
        elif table_id in violating_set:
            violating_ranks.append(rank)
    if not violating_ranks:
        return 1.0
    if not compliant_ranks:
        return 0.0
    correct = sum(c_rank < v_rank for c_rank in compliant_ranks for v_rank in violating_ranks)
    return correct / (len(compliant_ranks) * len(violating_ranks))


def rank_weight(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def group_wrd(
    query_ranking: Sequence[str],
    instruction_ranking: Sequence[str],
    labels: Mapping[str, int],
) -> float:
    query_ranks = {table_id: index for index, table_id in enumerate(query_ranking, start=1)}
    instruction_ranks = {
        table_id: index for index, table_id in enumerate(instruction_ranking, start=1)
    }

    def group_sum(label: int, ranks: Mapping[str, int]) -> float:
        return sum(
            rank_weight(ranks[table_id])
            for table_id, value in labels.items()
            if value == label and table_id in ranks
        )

    return sum(
        label * (group_sum(label, instruction_ranks) - group_sum(label, query_ranks))
        for label in (1, -1)
    )


def normalized_group_wrd(
    query_ranking: Sequence[str],
    instruction_ranking: Sequence[str],
    labels: Mapping[str, int],
) -> float | None:
    """Normalized group weighted rank difference (the final Group-NWRD metric)."""
    if not labels:
        return None
    raw = group_wrd(query_ranking, instruction_ranking, labels)
    all_documents = sorted(set(query_ranking) | set(instruction_ranking))
    ideal = sorted(all_documents, key=lambda table_id: labels.get(table_id, 0), reverse=True)
    worst = sorted(all_documents, key=lambda table_id: labels.get(table_id, 0))
    maximum = group_wrd(query_ranking, ideal, labels)
    minimum = group_wrd(query_ranking, worst, labels)
    if raw >= 0:
        return raw / maximum if maximum > 1e-9 else 1.0
    return raw / abs(minimum) if abs(minimum) > 1e-9 else -1.0


def top_k_labels(
    ranked: Sequence[str], instruction_gt: Iterable[str], query_gt: Iterable[str], k: int = 10
) -> list[int]:
    instruction_set = set(instruction_gt)
    violating_set = set(query_gt) - instruction_set
    return [
        1 if table_id in instruction_set else -1 if table_id in violating_set else 0
        for table_id in ranked[:k]
    ]
