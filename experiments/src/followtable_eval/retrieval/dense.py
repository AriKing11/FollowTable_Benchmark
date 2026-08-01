"""SentenceTransformer and Qwen dense baselines."""

from __future__ import annotations

from typing import Sequence

from .base import DenseRetrieverBase, sentence_transformer_kwargs


class SentenceTransformerRetriever(DenseRetrieverBase):
    def load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Dense retrieval requires sentence-transformers") from exc
        model_kwargs = sentence_transformer_kwargs(self.config.use_fp16)
        self.model = SentenceTransformer(
            self.model_source,
            trust_remote_code=True,
            model_kwargs=model_kwargs or None,
        )
        self.model.eval()

    def encode_queries(self, texts: Sequence[str]):
        return self.model.encode(
            [text[: self.max_text_length] for text in texts],
            convert_to_tensor=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

    def encode_documents(self, texts: Sequence[str]):
        return self.encode_queries(texts)


class QwenDenseRetriever(DenseRetrieverBase):
    def load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Qwen retrieval requires sentence-transformers") from exc
        model_kwargs = sentence_transformer_kwargs(self.config.use_fp16)
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            pass
        else:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        self.model = SentenceTransformer(
            self.model_source,
            trust_remote_code=True,
            model_kwargs=model_kwargs or None,
            tokenizer_kwargs={"padding_side": "left"},
        )
        self.model.eval()

    def encode_queries(self, texts: Sequence[str]):
        return self.model.encode(
            [text[: self.max_text_length] for text in texts],
            prompt_name="query",
            convert_to_tensor=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

    def encode_documents(self, texts: Sequence[str]):
        return self.model.encode(
            [text[: self.max_text_length] for text in texts],
            convert_to_tensor=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
