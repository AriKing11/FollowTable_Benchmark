"""BM25 baseline."""

from __future__ import annotations

import re
import math
from collections import Counter
from typing import Any

import numpy as np

from ..data import ReleasedDataset
from ..results import ranking_item
from .base import BaseRetriever


def tokenize(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", " ", text.lower())
    text = re.sub(r"[^\w\s\u4e00-\u9fff]", " ", text)
    return [token for token in text.split() if len(token) > 1]


class BM25Retriever(BaseRetriever):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.k1 = 1.5
        self.b = 0.75
        self.epsilon = 0.25
        self._document_frequencies: list[Counter[str]] = []
        self._document_lengths: np.ndarray | None = None
        self._idf: dict[str, float] = {}
        self._average_document_length = 0.0
        self._table_ids: list[str] = []

    def build_index(self, dataset: ReleasedDataset) -> None:
        corpus: list[list[str]] = []
        self._table_ids = []
        self._document_frequencies = []
        self._document_lengths = None
        self._idf = {}
        for table_id, text in dataset.iter_table_texts():
            if not text.strip():
                continue
            self._table_ids.append(table_id)
            # The final BM25 experiment indexed complete tables; character
            # truncation applies only to neural encoders.
            corpus.append(tokenize(text))
        if not corpus:
            raise ValueError(f"No readable tables in dataset {dataset.name}")
        self._document_frequencies = [Counter(document) for document in corpus]
        self._document_lengths = np.asarray([len(document) for document in corpus])
        self._average_document_length = float(self._document_lengths.mean())

        document_counts: Counter[str] = Counter()
        for frequencies in self._document_frequencies:
            document_counts.update(frequencies.keys())
        idf_sum = 0.0
        negative_terms = []
        corpus_size = len(corpus)
        for term, frequency in document_counts.items():
            idf = math.log(corpus_size - frequency + 0.5) - math.log(frequency + 0.5)
            self._idf[term] = idf
            idf_sum += idf
            if idf < 0:
                negative_terms.append(term)
        average_idf = idf_sum / len(self._idf) if self._idf else 0.0
        floor = self.epsilon * average_idf
        for term in negative_terms:
            self._idf[term] = floor

    def search(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        if self._document_lengths is None:
            raise RuntimeError("build_index() must be called before search()")
        scores = np.zeros(len(self._document_frequencies), dtype=np.float64)
        normalization = self.k1 * (
            1 - self.b
            + self.b * self._document_lengths / self._average_document_length
        )
        for term in tokenize(query):
            frequencies = np.asarray(
                [document.get(term, 0) for document in self._document_frequencies]
            )
            scores += self._idf.get(term, 0.0) * (
                frequencies * (self.k1 + 1) / (frequencies + normalization)
            )
        indices = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        limit = len(indices) if top_k is None else min(top_k, len(indices))
        return [ranking_item(self._table_ids[index], scores[index]) for index in indices[:limit]]
