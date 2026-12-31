
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.benchmarks.benchmark_suite import BenchmarkSuiteResult


def _implementation_summary_to_dict(summary: Any) -> dict:
    return {
        "run_count": summary.run_count,
        "total_generated_tokens": summary.total_generated_tokens,
        "mean_latency_seconds": summary.mean_latency_seconds,
        "median_latency_seconds": summary.median_latency_seconds,
        "p95_latency_seconds": summary.p95_latency_seconds,
        "aggregate_throughput_tokens_per_second": (
            summary.aggregate_throughput_tokens_per_second
        ),
        "mean_run_throughput_tokens_per_second": (
            summary.mean_run_throughput_tokens_per_second
        ),
        "peak_gpu_memory_bytes": summary.peak_gpu_memory_bytes,
    }


def _run_to_dict(run: Any) -> dict:
    return {
        "prompt_tokens": run.prompt_tokens,
        "generated_tokens": run.generated_tokens,
        "generated_token_ids": list(run.generated_token_ids),
        "total_latency_seconds": run.total_latency_seconds,
        "throughput_tokens_per_second": (
            run.generated_tokens / run.total_latency_seconds
        ),
        "peak_gpu_memory_bytes": run.peak_gpu_memory_bytes,
        "incremental_peak_gpu_memory_bytes": getattr(
            run,
            "incremental_peak_gpu_memory_bytes",
            None,
        ),
    }


class BenchmarkReporter:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def export(self, result: BenchmarkSuiteResult) -> dict[str, Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = self.output_dir / "benchmark_results.csv"
        json_path = self.output_dir / "benchmark_summary.json"
        markdown_path = self.output_dir / "benchmark_report.md"

        self._write_csv(result, csv_path)
        self._write_json(result, json_path)
        self._write_markdown(result, markdown_path)

        return {
            "csv": csv_path,
            "json": json_path,
            "markdown": markdown_path,
        }

    def _write_csv(
        self,
        result: BenchmarkSuiteResult,
        path: Path,
    ) -> None:
        fieldnames = [
            "model_id",
            "prompt_name",
            "implementation",
            "run_index",
            "prompt_tokens",
            "generated_tokens",
            "total_latency_seconds",
            "throughput_tokens_per_second",
            "peak_gpu_memory_bytes",
            "incremental_peak_gpu_memory_bytes",
            "outputs_match",
        ]

        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for case in result.cases:
                for implementation, runs in (
                    ("huggingface", case.hf_runs),
                    ("custom_engine", case.engine_runs),
                ):
                    for index, run in enumerate(runs, start=1):
                        row = _run_to_dict(run)

                        writer.writerow(
                            {
                                "model_id": result.model_id,
                                "prompt_name": case.prompt_name,
                                "implementation": implementation,
                                "run_index": index,
                                "prompt_tokens": row["prompt_tokens"],
                                "generated_tokens": row["generated_tokens"],
                                "total_latency_seconds": (
                                    row["total_latency_seconds"]
                                ),
                                "throughput_tokens_per_second": (
                                    row["throughput_tokens_per_second"]
                                ),
                                "peak_gpu_memory_bytes": (
                                    row["peak_gpu_memory_bytes"]
                                ),
                                "incremental_peak_gpu_memory_bytes": (
                                    row["incremental_peak_gpu_memory_bytes"]
                                ),
                                "outputs_match": case.outputs_match,
                            }
                        )

    def _write_json(
        self,
        result: BenchmarkSuiteResult,
        path: Path,
    ) -> None:
        payload = {
            "model_id": result.model_id,
            "warmup_runs": result.warmup_runs,
            "repetitions": result.repetitions,
            "all_outputs_match": result.all_outputs_match,
            "cases": [],
        }

        for case in result.cases:
            payload["cases"].append(
                {
                    "prompt_name": case.prompt_name,
                    "prompt_tokens": case.prompt_tokens,
                    "max_new_tokens": case.max_new_tokens,
                    "outputs_match": case.outputs_match,
                    "huggingface": {
                        "summary": _implementation_summary_to_dict(
                            case.hf_summary
                        ),
                        "runs": [
                            _run_to_dict(run) for run in case.hf_runs
                        ],
                    },
                    "custom_engine": {
                        "summary": _implementation_summary_to_dict(
                            case.engine_summary
                        ),
                        "runs": [
                            _run_to_dict(run) for run in case.engine_runs
                        ],
                    },
                }
            )

        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

    def _write_markdown(
        self,
        result: BenchmarkSuiteResult,
        path: Path,
    ) -> None:
        lines = [
            "# Benchmark Report",
            "",
            f"- Model: `{result.model_id}`",
            f"- Warmup runs per implementation and prompt: {result.warmup_runs}",
            f"- Measured repetitions per implementation and prompt: {result.repetitions}",
            f"- All generated outputs match: **{result.all_outputs_match}**",
            "",
            "## Results",
            "",
        ]

        for case in result.cases:
            hf = case.hf_summary
            engine = case.engine_summary

            latency_change = (
                (engine.median_latency_seconds / hf.median_latency_seconds) - 1
            ) * 100

            throughput_change = (
                (
                    engine.aggregate_throughput_tokens_per_second
                    / hf.aggregate_throughput_tokens_per_second
                ) - 1
            ) * 100

            lines.extend(
                [
                    f"### {case.prompt_name}",
                    "",
                    f"- Prompt tokens: {case.prompt_tokens}",
                    f"- Maximum new tokens: {case.max_new_tokens}",
                    f"- Exact output match: **{case.outputs_match}**",
                    "",
                    "| Metric | Hugging Face | Custom engine |",
                    "|---|---:|---:|",
                    (
                        f"| Median latency (s) | "
                        f"{hf.median_latency_seconds:.4f} | "
                        f"{engine.median_latency_seconds:.4f} |"
                    ),
                    (
                        f"| P95 latency (s) | "
                        f"{hf.p95_latency_seconds:.4f} | "
                        f"{engine.p95_latency_seconds:.4f} |"
                    ),
                    (
                        f"| Aggregate throughput (tokens/s) | "
                        f"{hf.aggregate_throughput_tokens_per_second:.2f} | "
                        f"{engine.aggregate_throughput_tokens_per_second:.2f} |"
                    ),
                    (
                        f"| Peak GPU memory (bytes) | "
                        f"{hf.peak_gpu_memory_bytes if hf.peak_gpu_memory_bytes is not None else 'N/A'} | "
                        f"{engine.peak_gpu_memory_bytes if engine.peak_gpu_memory_bytes is not None else 'N/A'} |"
                    ),
                    "",
                    f"- Custom-engine median latency change vs HF: {latency_change:+.2f}%",
                    f"- Custom-engine aggregate throughput change vs HF: {throughput_change:+.2f}%",
                    "",
                ]
            )

        lines.extend(
            [
                "## Methodology and interpretation",
                "",
                "- Each implementation uses the same tokenized prompt and generation limit.",
                "- Both implementations use greedy generation.",
                "- Warmup runs are excluded from measured results.",
                "- Latency is measured around the complete generation call.",
                "- CUDA synchronization is performed by each runner before and after generation.",
                "- Peak GPU memory is the maximum allocated memory observed during a run.",
                "- Exact token equality is checked between corresponding measured runs.",
                "- Negative throughput change means the custom engine is slower in this measurement.",
                "- These results describe this workload and environment; they do not establish general performance superiority.",
                "",
            ]
        )

        path.write_text("\n".join(lines), encoding="utf-8")
