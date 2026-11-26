"""Generation inference wrappers for transformers contrib."""

from __future__ import annotations

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.types import GeneratedText, Prompt, Seq

from hypergoal_transformers.shared.loading import build_pipeline


class TransformersTextGenerationBase(AlgorithmBase):
    """Base class for text-generation wrappers."""

    model_name: str
    hf_pipeline_task = "text-generation"
    include_return_full_text_kwarg = True
    default_batch_size = 4
    default_max_length = 256
    default_max_new_tokens = 128
    default_temperature = 1.0
    default_truncation = True
    default_do_sample = False

    def __init__(self) -> None:
        self._inference_batch_size = int(self.default_batch_size)
        self._inference_max_length = int(self.default_max_length)
        self._generation_max_new_tokens = int(self.default_max_new_tokens)
        self._generation_temperature = float(self.default_temperature)
        self._generation_truncation = bool(self.default_truncation)
        self._generation_do_sample = bool(self.default_do_sample)
        self._pipeline = None

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        self._pipeline = build_pipeline(
            task=self.hf_pipeline_task,
            model_name=self.model_name,
        )

    def run(self, X: Seq[Prompt]) -> Seq[GeneratedText]:
        if len(X) == 0:
            return []

        self._ensure_pipeline()

        generated: list[str] = []
        for start in range(0, len(X), self._inference_batch_size):
            batch = [
                str(value) for value in X[start : start + self._inference_batch_size]
            ]
            generation_kwargs = {
                "truncation": self._generation_truncation,
                "max_length": self._inference_max_length,
                "max_new_tokens": self._generation_max_new_tokens,
                "do_sample": self._generation_do_sample,
            }
            if self._generation_do_sample:
                generation_kwargs["temperature"] = self._generation_temperature
            if self.include_return_full_text_kwarg:
                generation_kwargs["return_full_text"] = False

            preds = self._pipeline(batch, **generation_kwargs)

            for pred in preds:
                generated.append(self._extract_generated_text(pred))

        return generated

    @staticmethod
    def _extract_generated_text(pred: object) -> str:
        if isinstance(pred, list):
            if not pred:
                return ""
            return TransformersTextGenerationBase._extract_generated_text(pred[0])

        if isinstance(pred, dict):
            for key in ("generated_text", "summary_text", "translation_text", "text"):
                value = pred.get(key)
                if value is not None:
                    return str(value)
            return ""

        return str(pred)


class TransformersConditionalGenerationBase(TransformersTextGenerationBase):
    """Base class for conditional text-generation wrappers (seq2seq/summarization)."""

    hf_pipeline_task = "text2text-generation"
    include_return_full_text_kwarg = False
