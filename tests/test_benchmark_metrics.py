import pytest

from src.benchmarks.metrics import (
    BenchmarkRunMetrics,
    percentile,
    summarize_runs,
)


def test_percentile():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]

    assert percentile(values, 0) == 10.0
    assert percentile(values, 50) == 30.0
    assert percentile(values, 95) == 48.0
    assert percentile(values, 100) == 50.0


def test_percentile_interpolates():
    assert percentile([10.0, 20.0, 30.0], 25) == 15.0


def test_percentile_rejects_invalid_input():
    with pytest.raises(ValueError):
        percentile([], 50)

    with pytest.raises(ValueError):
        percentile([1.0, 2.0], -1)

    with pytest.raises(ValueError):
        percentile([1.0, 2.0], 101)


def test_run_metrics_throughput():
    run = BenchmarkRunMetrics(
        prompt_tokens=20,
        generated_tokens=100,
        total_latency_seconds=4.0,
        ttft_seconds=0.04,
        inter_token_latencies_seconds=(0.04,) * 99,
        peak_gpu_memory_bytes=1024,
    )

    assert run.request_throughput_tokens_per_second == 25.0


def test_run_metrics_rejects_incorrect_itl_count():
    with pytest.raises(ValueError):
        BenchmarkRunMetrics(
            prompt_tokens=10,
            generated_tokens=3,
            total_latency_seconds=1.0,
            ttft_seconds=0.1,
            inter_token_latencies_seconds=(0.1,),
        )


def test_run_metrics_rejects_invalid_latency():
    with pytest.raises(ValueError):
        BenchmarkRunMetrics(
            prompt_tokens=10,
            generated_tokens=5,
            total_latency_seconds=0.0,
            ttft_seconds=0.1,
            inter_token_latencies_seconds=(0.1,) * 4,
        )


def test_summarize_runs():
    runs = [
        BenchmarkRunMetrics(
            prompt_tokens=10,
            generated_tokens=100,
            total_latency_seconds=4.0,
            ttft_seconds=0.04,
            inter_token_latencies_seconds=(0.04,) * 99,
            peak_gpu_memory_bytes=1000,
        ),
        BenchmarkRunMetrics(
            prompt_tokens=20,
            generated_tokens=100,
            total_latency_seconds=5.0,
            ttft_seconds=0.05,
            inter_token_latencies_seconds=(0.05,) * 99,
            peak_gpu_memory_bytes=1200,
        ),
    ]

    summary = summarize_runs(runs)

    assert summary.run_count == 2
    assert summary.total_prompt_tokens == 30
    assert summary.total_generated_tokens == 200

    assert summary.mean_latency_seconds == 4.5
    assert summary.median_latency_seconds == 4.5
    assert summary.p50_latency_seconds == 4.5
    assert summary.p95_latency_seconds == 4.95

    assert summary.mean_ttft_seconds == 0.045
    assert summary.median_ttft_seconds == 0.045
    assert summary.p95_ttft_seconds == pytest.approx(0.0495)

    assert summary.median_itl_seconds == 0.045
    assert summary.p95_itl_seconds == pytest.approx(0.05)

    assert summary.mean_request_throughput_tokens_per_second == 22.5
    assert summary.aggregate_throughput_tokens_per_second == pytest.approx(
        200 / 9
    )

    assert summary.peak_gpu_memory_bytes == 1200


def test_summarize_runs_without_gpu_memory():
    run = BenchmarkRunMetrics(
        prompt_tokens=10,
        generated_tokens=2,
        total_latency_seconds=1.0,
        ttft_seconds=0.2,
        inter_token_latencies_seconds=(0.3,),
    )

    summary = summarize_runs([run])

    assert summary.peak_gpu_memory_bytes is None


def test_summarize_runs_rejects_empty_input():
    with pytest.raises(ValueError):
        summarize_runs([])


def test_summary_can_be_serialized_to_dict():
    run = BenchmarkRunMetrics(
        prompt_tokens=10,
        generated_tokens=2,
        total_latency_seconds=1.0,
        ttft_seconds=0.2,
        inter_token_latencies_seconds=(0.3,),
    )

    result = summarize_runs([run]).to_dict()

    assert isinstance(result, dict)
    assert result["run_count"] == 1
    assert result["total_generated_tokens"] == 2
