from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from statistics import mean, median
from typing import Sequence


def _validate_non_negative_number(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number.")

    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative.")


def percentile(values: Sequence[float], percentile_value: float) -> float:
    """
    Calculate a percentile using linear interpolation.

    For example, percentile([10, 20, 30], 95) interpolates
    between the two highest observations.
    """
    if not values:
        raise ValueError("Cannot calculate percentile of empty values.")

    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile_value must be between 0 and 100.")

    ordered = sorted(values)

    if len(ordered) == 1:
        return float(ordered[0])

    position = (len(ordered) - 1) * percentile_value / 100
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)

    fraction = position - lower_index

    return float(
        ordered[lower_index]
        + fraction * (ordered[upper_index] - ordered[lower_index])
    )


@dataclass(frozen=True)
class BenchmarkRunMetrics:
    """Raw measurements from one completed inference request."""

    prompt_tokens: int
    generated_tokens: int

    total_latency_seconds: float
    ttft_seconds: float

    inter_token_latencies_seconds: tuple[float, ...] = ()

    peak_gpu_memory_bytes: int | None = None

    def __post_init__(self):
        for name, value in (
            ("prompt_tokens", self.prompt_tokens),
            ("generated_tokens", self.generated_tokens),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer.")

        if self.generated_tokens == 0:
            raise ValueError("generated_tokens must be greater than zero.")

        _validate_non_negative_number(
            self.total_latency_seconds,
            "total_latency_seconds",
        )

        _validate_non_negative_number(
            self.ttft_seconds,
            "ttft_seconds",
        )

        if self.total_latency_seconds <= 0:
            raise ValueError("total_latency_seconds must be greater than zero.")

        if self.ttft_seconds > self.total_latency_seconds:
            raise ValueError("TTFT cannot exceed total latency.")

        if len(self.inter_token_latencies_seconds) != self.generated_tokens - 1:
            raise ValueError(
                "Expected one ITL measurement between each pair "
                "of generated tokens."
            )

        for value in self.inter_token_latencies_seconds:
            _validate_non_negative_number(value, "inter-token latency")

        if self.peak_gpu_memory_bytes is not None:
            if (
                not isinstance(self.peak_gpu_memory_bytes, int)
                or isinstance(self.peak_gpu_memory_bytes, bool)
                or self.peak_gpu_memory_bytes < 0
            ):
                raise ValueError(
                    "peak_gpu_memory_bytes must be a non-negative integer "
                    "or None."
                )

    @property
    def request_throughput_tokens_per_second(self) -> float:
        return self.generated_tokens / self.total_latency_seconds


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated statistics across measured benchmark runs."""

    run_count: int
    total_prompt_tokens: int
    total_generated_tokens: int

    mean_latency_seconds: float
    median_latency_seconds: float
    p50_latency_seconds: float
    p95_latency_seconds: float

    mean_ttft_seconds: float
    median_ttft_seconds: float
    p95_ttft_seconds: float

    median_itl_seconds: float
    p95_itl_seconds: float

    mean_request_throughput_tokens_per_second: float
    aggregate_throughput_tokens_per_second: float

    peak_gpu_memory_bytes: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_runs(
    runs: Sequence[BenchmarkRunMetrics],
) -> BenchmarkSummary:
    """Calculate benchmark statistics from completed request runs."""

    if not runs:
        raise ValueError("At least one benchmark run is required.")

    latencies = [run.total_latency_seconds for run in runs]
    ttfts = [run.ttft_seconds for run in runs]

    itls = [
        latency
        for run in runs
        for latency in run.inter_token_latencies_seconds
    ]

    total_generated_tokens = sum(run.generated_tokens for run in runs)
    total_latency = sum(latencies)

    memory_values = [
        run.peak_gpu_memory_bytes
        for run in runs
        if run.peak_gpu_memory_bytes is not None
    ]

    return BenchmarkSummary(
        run_count=len(runs),
        total_prompt_tokens=sum(run.prompt_tokens for run in runs),
        total_generated_tokens=total_generated_tokens,

        mean_latency_seconds=mean(latencies),
        median_latency_seconds=median(latencies),
        p50_latency_seconds=percentile(latencies, 50),
        p95_latency_seconds=percentile(latencies, 95),

        mean_ttft_seconds=mean(ttfts),
        median_ttft_seconds=median(ttfts),
        p95_ttft_seconds=percentile(ttfts, 95),

        median_itl_seconds=median(itls) if itls else 0.0,
        p95_itl_seconds=percentile(itls, 95) if itls else 0.0,

        mean_request_throughput_tokens_per_second=mean(
            run.request_throughput_tokens_per_second
            for run in runs
        ),

        aggregate_throughput_tokens_per_second=(
            total_generated_tokens / total_latency
        ),

        peak_gpu_memory_bytes=max(memory_values) if memory_values else None,
    )
