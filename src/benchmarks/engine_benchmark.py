
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping

import torch


@dataclass(frozen=True)
class InferenceEngineRunResult:
    prompt_tokens: int
    generated_tokens: int
    generated_token_ids: tuple[int, ...]
    total_latency_seconds: float
    peak_gpu_memory_bytes: int | None
    incremental_peak_gpu_memory_bytes: int | None

    @property
    def throughput_tokens_per_second(self) -> float:
        return self.generated_tokens / self.total_latency_seconds


class InferenceEngineBenchmarkRunner:
    """Measures the existing manual prefill/decode InferenceEngine."""

    def __init__(
        self,
        engine: Any,
        device: str | torch.device | None = None,
    ) -> None:
        self.engine = engine

        if device is None:
            try:
                device = next(engine.model.parameters()).device
            except (AttributeError, StopIteration):
                device = "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

    def _prepare_inputs(self, inputs: Mapping[str, torch.Tensor]):
        if not isinstance(inputs, Mapping):
            raise ValueError("inputs must be a mapping.")

        input_ids = inputs.get("input_ids")

        if not isinstance(input_ids, torch.Tensor):
            raise ValueError("inputs must contain tensor input_ids.")

        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")

        if input_ids.shape[0] != 1:
            raise ValueError("Only batch size 1 is supported.")

        if input_ids.shape[1] == 0:
            raise ValueError("Prompt cannot be empty.")

        attention_mask = inputs.get("attention_mask")

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        elif not isinstance(attention_mask, torch.Tensor):
            raise ValueError("attention_mask must be a tensor.")
        elif attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape.")

        return {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
        }

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def run_once(
        self,
        inputs: dict[str, torch.Tensor],
        max_new_tokens: int,
    ) -> InferenceEngineRunResult:
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

        prepared_inputs = self._prepare_inputs(inputs)
        prompt_tokens = prepared_inputs["input_ids"].shape[1]

        baseline_memory = None

        if self.device.type == "cuda":
            self._synchronize()
            baseline_memory = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        self._synchronize()
        start = time.perf_counter()

        generated = self.engine.generate(
            prepared_inputs,
            max_new_tokens=max_new_tokens,
        )

        self._synchronize()
        end = time.perf_counter()

        if not isinstance(generated, torch.Tensor):
            raise RuntimeError("InferenceEngine.generate must return a tensor.")

        if generated.ndim != 2 or generated.shape[0] != 1:
            raise RuntimeError(
                "InferenceEngine.generate must return shape (1, generated_tokens)."
            )

        generated_token_ids = tuple(
            int(token) for token in generated[0].detach().cpu().tolist()
        )

        if not generated_token_ids:
            raise RuntimeError("InferenceEngine generated no tokens.")

        peak_memory = None
        incremental_peak_memory = None

        if self.device.type == "cuda":
            peak_memory = torch.cuda.max_memory_allocated(self.device)
            incremental_peak_memory = max(0, peak_memory - baseline_memory)

        return InferenceEngineRunResult(
            prompt_tokens=prompt_tokens,
            generated_tokens=len(generated_token_ids),
            generated_token_ids=generated_token_ids,
            total_latency_seconds=end - start,
            peak_gpu_memory_bytes=peak_memory,
            incremental_peak_gpu_memory_bytes=incremental_peak_memory,
        )
