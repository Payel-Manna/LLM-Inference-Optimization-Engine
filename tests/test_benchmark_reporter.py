
import csv
import json
from types import SimpleNamespace

from src.benchmarks.reporter import BenchmarkReporter


def make_run(tokens=(5, 6, 7), latency=1.0, memory=100):
    return SimpleNamespace(
        prompt_tokens=3,
        generated_tokens=len(tokens),
        generated_token_ids=tokens,
        total_latency_seconds=latency,
        peak_gpu_memory_bytes=memory,
        incremental_peak_gpu_memory_bytes=memory - 10,
    )


def make_summary():
    return SimpleNamespace(
        run_count=2,
        total_generated_tokens=6,
        mean_latency_seconds=1.0,
        median_latency_seconds=1.0,
        p95_latency_seconds=1.0,
        aggregate_throughput_tokens_per_second=3.0,
        mean_run_throughput_tokens_per_second=3.0,
        peak_gpu_memory_bytes=100,
    )


def make_result():
    case = SimpleNamespace(
        prompt_name="test_prompt",
        prompt_tokens=3,
        max_new_tokens=10,
        hf_runs=(make_run(), make_run()),
        engine_runs=(make_run(), make_run(latency=1.1)),
        hf_summary=make_summary(),
        engine_summary=make_summary(),
        outputs_match=True,
    )

    return SimpleNamespace(
        model_id="test/model",
        warmup_runs=1,
        repetitions=2,
        cases=(case,),
        all_outputs_match=True,
    )


def test_reporter_creates_all_output_files(tmp_path):
    reporter = BenchmarkReporter(tmp_path)

    paths = reporter.export(make_result())

    assert paths["csv"].exists()
    assert paths["json"].exists()
    assert paths["markdown"].exists()


def test_csv_contains_individual_runs(tmp_path):
    reporter = BenchmarkReporter(tmp_path)
    paths = reporter.export(make_result())

    with paths["csv"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 4
    assert {row["implementation"] for row in rows} == {
        "huggingface",
        "custom_engine",
    }
    assert rows[0]["prompt_name"] == "test_prompt"
    assert rows[0]["outputs_match"] == "True"


def test_json_contains_summaries_and_run_details(tmp_path):
    reporter = BenchmarkReporter(tmp_path)
    paths = reporter.export(make_result())

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))

    assert payload["model_id"] == "test/model"
    assert payload["all_outputs_match"] is True
    assert len(payload["cases"]) == 1

    case = payload["cases"][0]

    assert case["prompt_name"] == "test_prompt"
    assert case["huggingface"]["summary"]["run_count"] == 2
    assert len(case["custom_engine"]["runs"]) == 2


def test_markdown_contains_comparison_and_methodology(tmp_path):
    reporter = BenchmarkReporter(tmp_path)
    paths = reporter.export(make_result())

    report = paths["markdown"].read_text(encoding="utf-8")

    assert "# Benchmark Report" in report
    assert "Hugging Face" in report
    assert "Custom engine" in report
    assert "Median latency" in report
    assert "Aggregate throughput" in report
    assert "Methodology and interpretation" in report


def test_reporter_handles_missing_gpu_memory(tmp_path):
    result = make_result()
    result.cases[0].hf_runs[0].peak_gpu_memory_bytes = None
    result.cases[0].engine_runs[0].peak_gpu_memory_bytes = None

    reporter = BenchmarkReporter(tmp_path)
    paths = reporter.export(result)

    with paths["csv"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert rows[0]["peak_gpu_memory_bytes"] == ""
