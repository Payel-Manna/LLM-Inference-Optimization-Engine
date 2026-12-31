
from types import SimpleNamespace

import pytest
import torch

from src.benchmarks.benchmark_suite import BenchmarkSuite
from src.benchmarks.config import BenchmarkConfig
from src.benchmarks.workloads import BenchmarkPrompt


class FakeTokenizer:
    def __call__(self, text, return_tensors):
        assert return_tensors == "pt"

        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }


class FakeRunner:
    def __init__(self, token_ids=(5, 6, 7)):
        self.token_ids = token_ids
        self.calls = []

    def run_once(self, inputs, max_new_tokens):
        self.calls.append(max_new_tokens)

        return SimpleNamespace(
            prompt_tokens=inputs["input_ids"].shape[1],
            generated_tokens=len(self.token_ids),
            generated_token_ids=self.token_ids,
            total_latency_seconds=1.0,
            peak_gpu_memory_bytes=100,
        )


def make_suite(
    verify_outputs=True,
    warmup_runs=1,
    repetitions=3,
    hf_tokens=(5, 6, 7),
    engine_tokens=(5, 6, 7),
):
    config = BenchmarkConfig(
        max_new_tokens=10,
        warmup_runs=warmup_runs,
        repetitions=repetitions,
        verify_outputs=verify_outputs,
    )

    hf_runner = FakeRunner(hf_tokens)
    engine_runner = FakeRunner(engine_tokens)

    suite = BenchmarkSuite(
        hf_runner=hf_runner,
        engine_runner=engine_runner,
        tokenizer=FakeTokenizer(),
        config=config,
    )

    return suite, hf_runner, engine_runner


def test_suite_runs_warmups_and_repetitions():
    suite, hf_runner, engine_runner = make_suite(
        warmup_runs=2,
        repetitions=3,
    )

    result = suite.run(
        (BenchmarkPrompt("test", "hello world"),)
    )

    # Two warmups + three measured runs per implementation.
    assert len(hf_runner.calls) == 5
    assert len(engine_runner.calls) == 5
    assert result.cases[0].hf_summary.run_count == 3
    assert result.cases[0].engine_summary.run_count == 3


def test_suite_checks_exact_generated_token_equality():
    suite, _, _ = make_suite()

    result = suite.run(
        (BenchmarkPrompt("test", "hello world"),)
    )

    assert result.all_outputs_match is True
    assert result.cases[0].outputs_match is True


def test_suite_raises_on_output_mismatch_when_verification_enabled():
    suite, _, _ = make_suite(
        verify_outputs=True,
        hf_tokens=(5, 6, 7),
        engine_tokens=(5, 6, 8),
    )

    with pytest.raises(AssertionError, match="token mismatch"):
        suite.run((BenchmarkPrompt("test", "hello world"),))


def test_suite_records_mismatch_when_verification_disabled():
    suite, _, _ = make_suite(
        verify_outputs=False,
        hf_tokens=(5, 6, 7),
        engine_tokens=(5, 6, 8),
    )

    result = suite.run(
        (BenchmarkPrompt("test", "hello world"),)
    )

    assert result.all_outputs_match is False


def test_suite_calculates_summary_metrics():
    suite, _, _ = make_suite(repetitions=3)

    result = suite.run(
        (BenchmarkPrompt("test", "hello world"),)
    )

    summary = result.cases[0].hf_summary

    assert summary.run_count == 3
    assert summary.total_generated_tokens == 9
    assert summary.mean_latency_seconds == 1.0
    assert summary.median_latency_seconds == 1.0
    assert summary.aggregate_throughput_tokens_per_second == 3.0
    assert summary.peak_gpu_memory_bytes == 100


def test_suite_rejects_empty_prompt_list():
    suite, _, _ = make_suite()

    with pytest.raises(ValueError, match="At least one"):
        suite.run(())


def test_suite_rejects_duplicate_prompt_names():
    suite, _, _ = make_suite()

    prompts = (
        BenchmarkPrompt("same", "first prompt"),
        BenchmarkPrompt("same", "second prompt"),
    )

    with pytest.raises(ValueError, match="unique"):
        suite.run(prompts)


def test_suite_rejects_empty_tokenizer_output():
    class EmptyTokenizer:
        def __call__(self, text, return_tensors):
            return {"attention_mask": torch.ones((1, 3))}

    suite, _, _ = make_suite()
    suite.tokenizer = EmptyTokenizer()

    with pytest.raises(ValueError, match="input_ids"):
        suite.run((BenchmarkPrompt("test", "hello"),))
