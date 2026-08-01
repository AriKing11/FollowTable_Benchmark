"""Instruction-following retrievers used in the final experiments."""

from __future__ import annotations

from typing import Sequence

from .base import DenseRetrieverBase, sentence_transformer_kwargs


class NVEmbedRetriever(DenseRetrieverBase):
    score_scale = 100.0
    embeddings_are_normalized = True

    def load_model(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        model_kwargs = sentence_transformer_kwargs(self.config.use_fp16)
        self.model = SentenceTransformer(
            self.model_source,
            trust_remote_code=True,
            model_kwargs=model_kwargs or None,
        )
        self.model.max_seq_length = self.config.max_sequence_length
        self.model.tokenizer.padding_side = "right"
        self.model.eval()

    def _add_eos(self, texts: Sequence[str]) -> list[str]:
        eos = self.model.tokenizer.eos_token
        return [text[: self.max_text_length] + eos for text in texts]

    def encode_queries(self, texts: Sequence[str]):
        return self.model.encode(
            self._add_eos(texts),
            prompt=self.config.query_instruction,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

    def encode_documents(self, texts: Sequence[str]):
        return self.model.encode(
            self._add_eos(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )


class GritLMRetriever(DenseRetrieverBase):
    def load_model(self) -> None:
        import torch

        try:
            from gritlm import GritLM
        except ImportError:
            from sentence_transformers import SentenceTransformer

            self._native = False
            model_kwargs = sentence_transformer_kwargs(self.config.use_fp16)
            self.model = SentenceTransformer(
                self.model_source,
                trust_remote_code=True,
                model_kwargs=model_kwargs or None,
            )
            self.model.eval()
        else:
            self._native = True
            options = {"mode": "embedding"}
            if self.config.use_fp16:
                options["torch_dtype"] = torch.float16
            self.model = GritLM(self.model_source, **options)

    @staticmethod
    def _format_instruction(instruction: str) -> str:
        return f"<|user|>\n{instruction}\n<|embed|>\n" if instruction else "<|embed|>\n"

    def _encode(self, texts: Sequence[str], instruction: str):
        import torch

        truncated = [text[: self.max_text_length] for text in texts]
        formatted = self._format_instruction(instruction)
        if self._native:
            values = self.model.encode(
                truncated, instruction=formatted, batch_size=self.batch_size
            )
            return torch.as_tensor(values, dtype=torch.float32)
        return self.model.encode(
            [formatted + text for text in truncated],
            convert_to_tensor=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

    def encode_queries(self, texts: Sequence[str]):
        return self._encode(texts, self.config.query_instruction)

    def encode_documents(self, texts: Sequence[str]):
        return self._encode(texts, self.config.document_instruction)


class ReasonIRRetriever(DenseRetrieverBase):
    def load_model(self) -> None:
        from sentence_transformers import SentenceTransformer

        model_kwargs = sentence_transformer_kwargs(self.config.use_fp16)
        self.model = SentenceTransformer(
            self.model_source,
            trust_remote_code=True,
            model_kwargs=model_kwargs or None,
        )
        self.model.eval()

    def _encode(self, texts: Sequence[str], prompt: str):
        return self.model.encode(
            [text[: self.max_text_length] for text in texts],
            prompt=prompt,
            convert_to_tensor=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

    def encode_queries(self, texts: Sequence[str]):
        return self._encode(texts, self.config.query_instruction)

    def encode_documents(self, texts: Sequence[str]):
        return self._encode(texts, self.config.document_instruction)


class E5MistralRetriever(DenseRetrieverBase):
    def load_model(self) -> None:
        from sentence_transformers import SentenceTransformer

        model_kwargs = sentence_transformer_kwargs(self.config.use_fp16)
        self.model = SentenceTransformer(
            self.model_source,
            trust_remote_code=True,
            model_kwargs=model_kwargs or None,
        )
        self.model.max_seq_length = self.config.max_sequence_length
        self.model.eval()

    def encode_queries(self, texts: Sequence[str]):
        formatted = [
            f"Instruct: {self.config.query_instruction}\nQuery: {text[:self.max_text_length]}"
            for text in texts
        ]
        return self.model.encode(
            formatted,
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


class QwenInstructionRetriever(DenseRetrieverBase):
    def load_model(self) -> None:
        from sentence_transformers import SentenceTransformer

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
            prompt=self.config.query_instruction,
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


class InstructorXLRetriever(DenseRetrieverBase):
    def load_model(self) -> None:
        try:
            from InstructorEmbedding import INSTRUCTOR
        except ImportError as exc:
            raise ImportError("Instructor-XL requires InstructorEmbedding") from exc
        self.model = INSTRUCTOR(self.model_source)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def _encode(self, texts: Sequence[str], instruction: str):
        import torch

        inputs = [[instruction, text[: self.max_text_length]] for text in texts]
        values = self.model.encode(
            inputs, batch_size=self.batch_size, show_progress_bar=False
        )
        return torch.as_tensor(values, dtype=torch.float32)

    def encode_queries(self, texts: Sequence[str]):
        return self._encode(texts, self.config.query_instruction)

    def encode_documents(self, texts: Sequence[str]):
        return self._encode(texts, self.config.document_instruction)


class PromptrieverRetriever(DenseRetrieverBase):
    embeddings_are_normalized = True

    def load_model(self) -> None:
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModel, AutoTokenizer

        peft_config = PeftConfig.from_pretrained(self.model_source)
        base_source = peft_config.base_model_name_or_path
        # Some downloaded adapter configs contain a machine-local source path.
        # A missing private path is replaced by the public upstream identifier.
        from pathlib import Path

        if Path(base_source).is_absolute() and not Path(base_source).exists():
            base_source = "meta-llama/Llama-2-7b-hf"

        self.tokenizer = AutoTokenizer.from_pretrained(base_source)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "right"

        options = {"device_map": "auto"}
        if self.config.use_fp16:
            options["torch_dtype"] = torch.float16
        base_model = AutoModel.from_pretrained(base_source, **options)
        self.model = PeftModel.from_pretrained(base_model, self.model_source)
        self.model = self.model.merge_and_unload()
        self.model.eval()
        self.tokenizer.model_max_length = self.config.max_sequence_length

    def _tokenize(self, texts: Sequence[str]):
        batch = self.tokenizer(
            list(texts),
            max_length=self.config.max_sequence_length - 1,
            return_token_type_ids=False,
            return_attention_mask=False,
            padding=False,
            truncation=True,
        )
        batch["input_ids"] = [
            input_ids + [self.tokenizer.eos_token_id]
            for input_ids in batch["input_ids"]
        ]
        return self.tokenizer.pad(
            batch,
            padding=True,
            pad_to_multiple_of=8,
            return_attention_mask=True,
            return_tensors="pt",
        )

    def _encode(self, formatted_texts: Sequence[str]):
        import torch

        batch = self._tokenize(formatted_texts)
        device = next(self.model.parameters()).device
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad(), torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=torch.cuda.is_available() and self.config.use_fp16,
        ):
            outputs = self.model(**batch)
            sequence_lengths = batch["attention_mask"].sum(dim=1) - 1
            rows = torch.arange(outputs.last_hidden_state.shape[0], device=device)
            embeddings = outputs.last_hidden_state[rows, sequence_lengths]
            return torch.nn.functional.normalize(embeddings, p=2, dim=-1)

    def encode_queries(self, texts: Sequence[str]):
        formatted = [f"query:  {text[:self.max_text_length].strip()}".strip() for text in texts]
        return self._encode(formatted)

    def encode_documents(self, texts: Sequence[str]):
        formatted = [f"passage:  {text[:self.max_text_length].strip()}".strip() for text in texts]
        return self._encode(formatted)
