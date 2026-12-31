from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class HuggingFaceRunResult:
    """Result from one Hugging Face generation run."""

    prompt_tokens: int
    generated_tokens: int
    generated_token_ids: tuple[int, ...]

    total_latency_seconds: float

    peak_gpu_memory_bytes: int | None
    incremental_peak_gpu_memory_bytes: int | None

    @property
    def throughput_tokens_per_second(self) -> float:
        return self.generated_tokens / self.total_latency_seconds


@dataclass(frozen=True)
class HuggingFaceDiagnosticResult:
    """Token-level timing from a diagnostic generation run."""

    prompt_tokens: int
    generated_tokens: int
    generated_token_ids: tuple[int, ...]

    total_latency_seconds: float
    ttft_seconds: float
    inter_token_latencies_seconds: tuple[float, ...]

    @property
    def median_itl_seconds(self) -> float:
        if not self.inter_token_latencies_seconds:
            return 0.0

        values = sorted(self.inter_token_latencies_seconds)
        middle = len(values) // 2

        if len(values) % 2:
            return values[middle]

        return (values[middle - 1] + values[middle]) / 2


class _TokenTimingStreamer:
    """
    Minimal streamer that records when generated tokens are emitted.

    The initial prompt passed by generate() is ignored.
    CUDA synchronization is intentionally performed for diagnostic timing.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.timestamps: list[float] = []
        self._first_put = True

    def put(self, value: torch.Tensor) -> None:
        if self._first_put:
            self._first_put = False
            return

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self.timestamps.append(time.perf_counter())

    def end(self) -> None:
        pass


class HuggingFaceBaselineRunner:
    """Runs Hugging Face greedy generation for benchmark comparisons."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str | torch.device | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer

        if device is None:
            try:
                device = next(model.parameters()).device
            except (AttributeError, StopIteration):
                device = "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define eos_token_id.")

        self.eos_token_id = tokenizer.eos_token_id
        self.pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    def _prepare_inputs(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if "input_ids" not in inputs:
            raise ValueError("inputs must contain input_ids.")

        input_ids = inputs["input_ids"]

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor.")

        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Only batch size 1 is supported.")

        if input_ids.shape[1] == 0:
            raise ValueError("Input prompt cannot be empty.")

        attention_mask = inputs.get("attention_mask")

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape.")

        return (
            input_ids.to(self.device),
            attention_mask.to(self.device),
        )

    def _generation_kwargs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
    ) -> dict:
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "use_cache": True,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.eos_token_id,
        }

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def run_once(
        self,
        inputs: dict[str, torch.Tensor],
        max_new_tokens: int,
    ) -> HuggingFaceRunResult:
        """
        Run normal greedy generation and measure end-to-end latency.

        No synchronization is performed between generated tokens.
        """

        input_ids, attention_mask = self._prepare_inputs(inputs)

        kwargs = self._generation_kwargs(
            input_ids,
            attention_mask,
            max_new_tokens,
        )

        baseline_memory = None

        if self.device.type == "cuda":
            self._synchronize()

            baseline_memory = torch.cuda.memory_allocated(self.device)

            torch.cuda.reset_peak_memory_stats(self.device)

        self._synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            output = self.model.generate(**kwargs)

        self._synchronize()
        end = time.perf_counter()

        generated_ids = output[0, input_ids.shape[1]:].tolist()

        if not generated_ids:
            raise RuntimeError("Generation returned no tokens.")

        peak_memory = None
        incremental_peak_memory = None

        if self.device.type == "cuda":
            peak_memory = torch.cuda.max_memory_allocated(self.device)

            incremental_peak_memory = max(
                0,
                peak_memory - baseline_memory,
            )

        return HuggingFaceRunResult(
            prompt_tokens=input_ids.shape[1],
            generated_tokens=len(generated_ids),
            generated_token_ids=tuple(generated_ids),
            total_latency_seconds=end - start,
            peak_gpu_memory_bytes=peak_memory,
            incremental_peak_gpu_memory_bytes=incremental_peak_memory,
        )

    def profile_once(
        self,
        inputs: dict[str, torch.Tensor],
        max_new_tokens: int,
    ) -> HuggingFaceDiagnosticResult:
        """
        Run generation with token-level timing.

        This is diagnostic only. Synchronization after every token adds
        overhead and makes the result unsuitable for primary throughput
        comparisons.
        """

        input_ids, attention_mask = self._prepare_inputs(inputs)

        kwargs = self._generation_kwargs(
            input_ids,
            attention_mask,
            max_new_tokens,
        )

        streamer = _TokenTimingStreamer(self.device)

        self._synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            output = self.model.generate(
                **kwargs,
                streamer=streamer,
            )

        self._synchronize()
        end = time.perf_counter()

        generated_ids = output[0, input_ids.shape[1]:].tolist()

        if len(streamer.timestamps) != len(generated_ids):
            raise RuntimeError(
                "Streamer token count does not match generated output: "
                f"{len(streamer.timestamps)} timings for "
                f"{len(generated_ids)} tokens."
            )

        if not streamer.timestamps:
            raise RuntimeError("No token timing observations were recorded.")

        ttft = streamer.timestamps[0] - start

        itls = tuple(
            current - previous
            for previous, current in zip(
                streamer.timestamps,
                streamer.timestamps[1:],
            )
        )

        return HuggingFaceDiagnosticResult(
            prompt_tokens=input_ids.shape[1],
            generated_tokens=len(generated_ids),
            generated_token_ids=tuple(generated_ids),
            total_latency_seconds=end - start,
            ttft_seconds=ttft,
            inter_token_latencies_seconds=itls,
        )
