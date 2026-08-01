"""Final FollowIR, Rank1 and RankZephyr reranker adapters."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..data import ReleasedDataset
from ..results import ranking_item
from .base import BaseReranker


def _shutdown_vllm(llm: Any) -> None:
    """Release vLLM executors and process groups after a short-lived run."""
    if llm is None:
        return
    engine = getattr(llm, "llm_engine", None)
    executor = getattr(engine, "model_executor", None)
    shutdown = getattr(executor, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            pass
    try:
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
    except (ImportError, RuntimeError, AttributeError):
        pass


class FollowIRReranker(BaseReranker):
    template = """<s> [INST] You are an expert Google searcher, whose job is to determine if the following document is relevant to the query (true/false). Answer using only one word, one of those two choices.
Query: {query}
Document: {text}
Relevant (only output one word, either "true" or "false"): [/INST] """

    def load_model(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if self.config.use_fp16 else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_source,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_source, padding_side="left"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        vocabulary = self.tokenizer.get_vocab()
        if "false" not in vocabulary or "true" not in vocabulary:
            raise ValueError("FollowIR tokenizer must contain single 'false' and 'true' tokens")
        self.false_token_id = vocabulary["false"]
        self.true_token_id = vocabulary["true"]

    def rerank(
        self, query: str, table_ids: Sequence[str], dataset: ReleasedDataset
    ) -> list[dict[str, Any]]:
        import torch

        results: list[dict[str, Any]] = []
        dtype = torch.float16 if self.config.use_fp16 else torch.float32
        for start in range(0, len(table_ids), self.batch_size):
            batch_ids = list(table_ids[start : start + self.batch_size])
            valid_ids: list[str] = []
            prompts: list[str] = []
            for table_id in batch_ids:
                text = dataset.read_table(table_id)
                if text.strip():
                    valid_ids.append(table_id)
                    prompts.append(
                        self.template.format(query=query, text=text[: self.max_text_length])
                    )
            if not prompts:
                continue
            tokens = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=4096,
                return_tensors="pt",
            )
            input_device = self.model.get_input_embeddings().weight.device
            tokens = {key: value.to(input_device) for key, value in tokens.items()}
            with torch.no_grad(), torch.autocast(
                device_type="cuda",
                dtype=dtype,
                enabled=torch.cuda.is_available() and self.config.use_fp16,
            ):
                output = self.model(**tokens)
                logits = output.logits[:, -1, [self.false_token_id, self.true_token_id]]
                probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist()
            results.extend(
                ranking_item(table_id, score)
                for table_id, score in zip(valid_ids, probabilities)
            )
            del tokens, output, logits
        results.sort(key=lambda item: item["score"], reverse=True)
        return results


class Rank1Reranker(BaseReranker):
    """Minimal Rank1 vLLM inference adapter.

    This extracts the inference path used by the final experiment from the
    MIT-licensed orionw/rank1 implementation, without importing its MTEB
    evaluation registry.
    """

    context_size = 16000
    max_output_tokens = 8192

    def load_model(self) -> None:
        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError(
                "Rank1 requires transformers and vLLM; see envs/rank1.yml"
            ) from exc

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_source)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.true_token = self.tokenizer(
            " true", add_special_tokens=False
        ).input_ids[0]
        self.false_token = self.tokenizer(
            " false", add_special_tokens=False
        ).input_ids[0]
        self.model = LLM(
            model=self.model_source,
            tensor_parallel_size=1,
            trust_remote_code=True,
            max_model_len=self.context_size,
            gpu_memory_utilization=0.9,
            dtype="float16" if self.config.use_fp16 else "float32",
        )
        self.sampling_params = SamplingParams(
            temperature=0,
            max_tokens=self.max_output_tokens,
            logprobs=20,
            stop=["</think> true", "</think> false"],
            skip_special_tokens=False,
        )

    @staticmethod
    def _prompt(query: str, passage: str) -> str:
        return (
            "Determine if the following passage is relevant to the query. "
            "Answer only with 'true' or 'false'.\n"
            f"Query: {query}\n"
            f"Passage: {passage}\n"
            "<think>"
        )

    def _probability(self, logprobs) -> float | None:
        if self.true_token not in logprobs or self.false_token not in logprobs:
            return None
        true_probability = math.exp(logprobs[self.true_token].logprob)
        false_probability = math.exp(logprobs[self.false_token].logprob)
        return true_probability / (true_probability + false_probability)

    @staticmethod
    def _clean_incomplete_text(text: str) -> str:
        text = text.rstrip()
        if not text.endswith((".", "!", "?")):
            last_punctuation = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_punctuation >= 0:
                text = text[: last_punctuation + 1]
        return text.strip()

    def _force_decision(self, prompts: list[str], texts: list[str]) -> list[float]:
        from vllm import SamplingParams

        forced_prompts = [
            f"{prompt}\n{self._clean_incomplete_text(text)}\n</think>"
            for prompt, text in zip(prompts, texts)
        ]
        parameters = SamplingParams(
            temperature=0,
            max_tokens=1,
            logprobs=20,
            allowed_token_ids=[self.true_token, self.false_token],
            skip_special_tokens=False,
        )
        outputs = self.model.generate(forced_prompts, parameters)
        scores = []
        for output in outputs:
            generated = output.outputs[0]
            if not generated.logprobs:
                raise RuntimeError("Rank1 forced decision returned no token probabilities")
            score = self._probability(generated.logprobs[-1])
            if score is None:
                raise RuntimeError("Rank1 forced decision omitted true/false probabilities")
            scores.append(score)
        return scores

    def _predict(self, prompts: list[str]) -> list[float]:
        outputs = self.model.generate(prompts, self.sampling_params)
        scores: list[float | None] = [None] * len(prompts)
        incomplete_indices: list[int] = []
        incomplete_texts: list[str] = []
        for index, output in enumerate(outputs):
            generated = output.outputs[0]
            score = (
                self._probability(generated.logprobs[-1])
                if generated.logprobs
                else None
            )
            if score is None:
                incomplete_indices.append(index)
                incomplete_texts.append(generated.text)
            else:
                scores[index] = score
        if incomplete_indices:
            fixed_scores = self._force_decision(
                [prompts[index] for index in incomplete_indices], incomplete_texts
            )
            for index, score in zip(incomplete_indices, fixed_scores):
                scores[index] = score
        if any(score is None for score in scores):
            raise RuntimeError("Rank1 produced an incomplete score list")
        return [float(score) for score in scores]

    def rerank(
        self, query: str, table_ids: Sequence[str], dataset: ReleasedDataset
    ) -> list[dict[str, Any]]:
        prompts: list[str] = []
        valid_ids: list[str] = []
        for table_id in table_ids:
            text = dataset.read_table(table_id)
            if text.strip():
                valid_ids.append(table_id)
                prompts.append(self._prompt(query, text[: self.max_text_length]))
        if not prompts:
            return []
        scores = self._predict(prompts)
        if len(scores) != len(valid_ids):
            raise RuntimeError(
                f"Rank1 returned {len(scores)} scores for {len(valid_ids)} candidates"
            )
        results = [
            ranking_item(table_id, score)
            for table_id, score in zip(valid_ids, scores)
        ]
        results.sort(key=lambda item: item["score"], reverse=True)
        return results

    def close(self) -> None:
        _shutdown_vllm(self.model)
        self.sampling_params = None
        super().close()


class RankZephyrReranker(BaseReranker):
    def __init__(self, *args, window_size: int = 20, step_size: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_size = window_size
        self.step_size = step_size
        self.reranker: Any = None

    def load_model(self) -> None:
        try:
            import vllm
            from rank_llm.rerank.listwise import RankListwiseOSLLM
        except ImportError as exc:
            raise ImportError("RankZephyr requires the rank-llm environment") from exc

        # rank-llm 0.25.7 passes ``context_size`` to its prompt builder but not
        # to vLLM. RankZephyr advertises a 32K model context, whose default KV
        # cache does not fit on a 24 GB GPU even though this experiment uses 4K.
        original_llm = vllm.LLM

        def bounded_llm(*args, **kwargs):
            kwargs.setdefault("max_model_len", 4096)
            return original_llm(*args, **kwargs)

        vllm.LLM = bounded_llm
        try:
            self.reranker = RankListwiseOSLLM(
                model=self.model_source,
                context_size=4096,
                window_size=self.window_size,
                stride=self.step_size,
                num_gpus=1,
            )
        finally:
            vllm.LLM = original_llm

    def rerank(
        self, query: str, table_ids: Sequence[str], dataset: ReleasedDataset
    ) -> list[dict[str, Any]]:
        from rank_llm.data import Candidate, Query, Request

        candidates = []
        valid_ids: list[str] = []
        for index, table_id in enumerate(table_ids):
            text = dataset.read_table(table_id)
            if not text.strip():
                continue
            valid_ids.append(table_id)
            candidates.append(
                Candidate(
                    docid=str(len(valid_ids) - 1),
                    score=1.0 - index * 0.0001,
                    doc={"text": text[: self.max_text_length], "table_id": table_id},
                )
            )
        if not candidates:
            return []
        request = Request(query=Query(text=query, qid="q0"), candidates=candidates)
        outputs = self.reranker.rerank_batch(
            requests=[request],
            rank_start=0,
            rank_end=len(candidates),
            window_size=min(self.window_size, len(candidates)),
            shuffle_candidates=False,
        )
        if len(outputs) != 1 or len(outputs[0].candidates) != len(candidates):
            raise RuntimeError("RankZephyr returned an incomplete candidate ranking")
        total = len(candidates)
        return [
            ranking_item(
                candidate.doc.get("table_id", valid_ids[int(candidate.docid)]),
                (total - rank) / total,
            )
            for rank, candidate in enumerate(outputs[0].candidates)
        ]

    def close(self) -> None:
        handler = getattr(self.reranker, "_vllm_handler", None)
        _shutdown_vllm(getattr(handler, "_vllm", None))
        self.reranker = None
        super().close()
