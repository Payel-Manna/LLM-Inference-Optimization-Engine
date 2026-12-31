
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median
from typing import Any

import torch

from src.benchmarks.config import BenchmarkConfig
from src.benchmarks.workloads import BenchmarkPrompt, DEFAULT_PROMPTS


@dataclass(frozen=True)
class ImplementationSummary:
    run_count: int
    total_generated_tokens: int
    mean_latency_seconds: float
    median_latency_seconds: float
    p95_latency_seconds: float
    aggregate_throughput_tokens_per_second: float
    mean_run_throughput_tokens_per_second: float
    peak_gpu_memory_bytes: int | None


@dataclass(frozen=True)
class BenchmarkCaseResult:
    prompt_name: str
    prompt_tokens: int
    max_new_tokens: int
    hf_runs: tuple[Any, ...]
    engine_runs: tuple[Any, ...]
    hf_summary: ImplementationSummary
    engine_summary: ImplementationSummary
    outputs_match: bool


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    model_id: str
    repetitions: int
    warmup_runs: int
    cases: tuple[BenchmarkCaseResult, ...]

    @property
    def all_outputs_match(self) -> bool:
        return all(case.outputs_match for case in self.cases)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("Cannot calculate percentile from empty values.")

    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100.")

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def _summarize_runs(runs: tuple[Any, ...]) -> ImplementationSummary:
    if not runs:
        raise ValueError("At least one measured run is required.")

    latencies = [run.total_latency_seconds for run in runs]
    generated_tokens = sum(run.generated_tokens for run in runs)
    total_latency = sum(latencies)

    if total_latency <= 0:
        raise ValueError("Total benchmark latency must be positive.")

    run_throughputs = [
        run.generated_tokens / run.total_latency_seconds
        for run in runs
    ]

    memory_values = [
        run.peak_gpu_memory_bytes
        for run in runs
        if run.peak_gpu_memory_bytes is not None
    ]

    return ImplementationSummary(
        run_count=len(runs),
        total_generated_tokens=generated_tokens,
        mean_latency_seconds=mean(latencies),
        median_latency_seconds=median(latencies),
        p95_latency_seconds=_percentile(latencies, 95),
        aggregate_throughput_tokens_per_second=(
            generated_tokens / total_latency
        ),
        mean_run_throughput_tokens_per_second=mean(run_throughputs),
        peak_gpu_memory_bytes=max(memory_values) if memory_values else None,
    )


class BenchmarkSuite:
    """Runs comparable Hugging Face and custom-engine benchmarks."""

    def __init__(
        self,
        hf_runner: Any,
        engine_runner: Any,
        tokenizer: Any,
        config: BenchmarkConfig,
    ) -> None:
        self.hf_runner = hf_runner
        self.engine_runner = engine_runner
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        self.config = config

        if not callable(self.tokenizer):
            raise ValueError("tokenizer must be callable.")

    def _tokenize(self, prompt: BenchmarkPrompt) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            prompt.text,
            return_tensors="pt",
        )

        inputs = {
            key: value
            for key, value in encoded.items()
            if isinstance(value, torch.Tensor)
        }

        if "input_ids" not in inputs:
            raise ValueError("Tokenizer output must contain input_ids.")

        if inputs["input_ids"].ndim != 2:
            raise ValueError("Tokenizer input_ids must be two-dimensional.")

        if inputs["input_ids"].shape[0] != 1:
            raise ValueError("Benchmark workloads must tokenize to batch size 1.")

        if inputs["input_ids"].shape[1] == 0:
            raise ValueError("Benchmark prompt cannot be empty.")

        if "attention_mask" not in inputs:
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

        return inputs

    def _run_warmups(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> None:
        for _ in range(self.config.warmup_runs):
            self.hf_runner.run_once(
                inputs,
                max_new_tokens=self.config.max_new_tokens,
            )

            self.engine_runner.run_once(
                inputs,
                max_new_tokens=self.config.max_new_tokens,
            )

    def _run_measured(
        self,
        runner: Any,
        inputs: dict[str, torch.Tensor],
    ) -> tuple[Any, ...]:
        return tuple(
            runner.run_once(
                inputs,
                max_new_tokens=self.config.max_new_tokens,
            )
            for _ in range(self.config.repetitions)
        )

    def run(
        self,
        prompts: tuple[BenchmarkPrompt, ...] = DEFAULT_PROMPTS,
    ) -> BenchmarkSuiteResult:
        if not prompts:
            raise ValueError("At least one benchmark prompt is required.")

        names = [prompt.name for prompt in prompts]

        if len(names) != len(set(names)):
            raise ValueError("Benchmark prompt names must be unique.")

        cases = []

        for prompt in prompts:
            inputs = self._tokenize(prompt)
            prompt_tokens = inputs["input_ids"].shape[1]

            self._run_warmups(inputs)

            # Alternate which implementation runs first to reduce
            # systematic ordering bias across benchmark cases.
            hf_runs, engine_runs = self._run_measured_pair(inputs)

            outputs_match = all(
                hf.generated_token_ids == engine.generated_token_ids
                for hf, engine in zip(hf_runs, engine_runs)
            )

            if self.config.verify_outputs and not outputs_match:
                raise AssertionError(
                    f"Generated token mismatch for workload '{prompt.name}'."
                )

            cases.append(
                BenchmarkCaseResult(
                    prompt_name=prompt.name,
                    prompt_tokens=prompt_tokens,
                    max_new_tokens=self.config.max_new_tokens,
                    hf_runs=hf_runs,
                    engine_runs=engine_runs,
                    hf_summary=_summarize_runs(hf_runs),
                    engine_summary=_summarize_runs(engine_runs),
                    outputs_match=outputs_match,
                )
            )

        return BenchmarkSuiteResult(
            model_id=self.config.model_id,
            repetitions=self.config.repetitions,
            warmup_runs=self.config.warmup_runs,
            cases=tuple(cases),
        )
   
    
    def _run_measured_pair(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        hf_runs = []
        engine_runs = []

        for index in range(self.config.repetitions):
            if index % 2 == 0:
                hf_runs.append(
                    self.hf_runner.run_once(
                        inputs,
                        max_new_tokens=self.config.max_new_tokens,
                    )
                )
                engine_runs.append(
                    self.engine_runner.run_once(
                        inputs,
                        max_new_tokens=self.config.max_new_tokens,
                    )
                )
            else:
                engine_runs.append(
                    self.engine_runner.run_once(
                        inputs,
                        max_new_tokens=self.config.max_new_tokens,
                    )
                )
                hf_runs.append(
                    self.hf_runner.run_once(
                        inputs,
                        max_new_tokens=self.config.max_new_tokens,
                    )
                )

        return tuple(hf_runs), tuple(engine_runs)
