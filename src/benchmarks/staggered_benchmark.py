
from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from src.benchmarks.concurrent_benchmark import (
    MAX_NEW_TOKENS,
    MODEL_ID,
    NUM_BLOCKS,
    BLOCK_SIZE,
    create_engine,
    percentile,
    prepare_prompts,
)
from src.scheduler.request import Request


TOTAL_REQUESTS = 8

# New cohorts are admitted while earlier cohorts are still decoding.
ARRIVAL_SCHEDULE = {
    0: (0, 1),
    5: (2, 3),
    10: (4, 5),
    15: (6, 7),
}

WARMUP_RUNS = 1
MEASURED_RUNS = 5


def validate_schedule() -> None:
    """Validate that every request appears exactly once."""
    scheduled = [
        request_index
        for indices in ARRIVAL_SCHEDULE.values()
        for request_index in indices
    ]

    if len(scheduled) != TOTAL_REQUESTS:
        raise ValueError("Arrival schedule has an incorrect request count.")

    if len(set(scheduled)) != TOTAL_REQUESTS:
        raise ValueError("Arrival schedule contains duplicate requests.")

    if set(scheduled) != set(range(TOTAL_REQUESTS)):
        raise ValueError("Arrival schedule must contain request indices 0-7.")

    if any(iteration < 0 for iteration in ARRIVAL_SCHEDULE):
        raise ValueError("Arrival iterations cannot be negative.")


def run_staggered_trial(
    model: Any,
    tokenizer: Any,
    run_number: int,
) -> dict[str, Any]:
    validate_schedule()

    device = next(model.parameters()).device

    encoded_prompts = prepare_prompts(
        tokenizer,
        TOTAL_REQUESTS,
    )

    max_prompt_length = max(
        len(token_ids)
        for _, token_ids in encoded_prompts
    )

    # Prepare engine with capacity for all eight requests.
    engine, manager, allocator = create_engine(
        model=model,
        tokenizer=tokenizer,
        concurrency=TOTAL_REQUESTS,
        max_prompt_length=max_prompt_length,
    )

    requests: dict[str, Request] = {}
    arrival_times: dict[str, float] = {}
    first_token_times: dict[str, float] = {}
    completion_times: dict[str, float] = {}

    active_request_ids: set[str] = set()

    peak_active_requests = 0
    peak_allocated_blocks = allocator.allocated_count

    prefill_batch_sizes = []
    decode_batch_sizes = []

    iteration_count = 0
    next_arrival_iteration = min(ARRIVAL_SCHEDULE)

    if allocator.allocated_count != 0:
        raise RuntimeError(
            "KV blocks were allocated before request execution."
        )

    torch.cuda.synchronize(device)

    baseline_memory = None

    if device.type == "cuda":
        baseline_memory = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    while (
        next_arrival_iteration is not None
        or engine.scheduler.active_requests
    ):
        # Admit the cohort scheduled for this iteration.
        if iteration_count in ARRIVAL_SCHEDULE:
            request_indices = ARRIVAL_SCHEDULE[iteration_count]

            for request_index in request_indices:
                request_id = f"request-{request_index}"

                _, token_ids = encoded_prompts[request_index]

                request = Request(
                    request_id=request_id,
                    prompt_token_ids=token_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                )

                arrival_time = time.perf_counter()

                admitted = engine.submit(request)

                if not admitted:
                    raise RuntimeError(
                        f"Request admission failed: {request_id}"
                    )

                requests[request_id] = request
                arrival_times[request_id] = arrival_time
                active_request_ids.add(request_id)

            peak_active_requests = max(
                peak_active_requests,
                len(active_request_ids),
            )

        # Find the next scheduled arrival.
        future_arrivals = [
            iteration
            for iteration in ARRIVAL_SCHEDULE
            if iteration > iteration_count
        ]

        next_arrival_iteration = (
            min(future_arrivals)
            if future_arrivals
            else None
        )

        # If there are no active requests, advance to the next cohort.
        if not engine.scheduler.active_requests:
            if next_arrival_iteration is None:
                break

            iteration_count = next_arrival_iteration
            continue

        iteration = engine.run_iteration()
        iteration_count += 1

        if iteration.prefill_request_ids:
            prefill_batch_sizes.append(
                len(iteration.prefill_request_ids)
            )

        if iteration.decode_request_ids:
            decode_batch_sizes.append(
                len(iteration.decode_request_ids)
            )

        # Track peak physical KV allocation after every iteration.
        peak_allocated_blocks = max(
            peak_allocated_blocks,
            allocator.allocated_count,
        )

        # Capture first-token and completion timestamps.
        # Request timestamps are measured after the iteration that
        # produces the corresponding token or completion.
        now = time.perf_counter()

        for request_id, request in requests.items():
            if (
                request_id not in first_token_times
                and request.generated_token_ids
            ):
                first_token_times[request_id] = now

        for request_id in iteration.completed_request_ids:
            completion_times[request_id] = now
            active_request_ids.discard(request_id)

        if iteration.failed_request_ids:
            raise RuntimeError(
                "Requests failed: "
                f"{iteration.failed_request_ids}"
            )

        if (
            not iteration.prefill_request_ids
            and not iteration.decode_request_ids
            and engine.scheduler.active_requests
        ):
            raise RuntimeError(
                "Scheduler made no progress while requests remained active."
            )

    torch.cuda.synchronize(device)

    end = time.perf_counter()

    total_latency = end - start

    if len(requests) != TOTAL_REQUESTS:
        raise RuntimeError(
            f"Submitted {len(requests)} requests; "
            f"expected {TOTAL_REQUESTS}."
        )

    if len(completion_times) != TOTAL_REQUESTS:
        raise RuntimeError(
            f"Completed {len(completion_times)} requests; "
            f"expected {TOTAL_REQUESTS}."
        )

    if len(first_token_times) != TOTAL_REQUESTS:
        raise RuntimeError(
            "Not all requests produced a first token."
        )

    ttft_values = [
        first_token_times[request_id] - arrival_times[request_id]
        for request_id in requests
    ]

    request_latencies = [
        completion_times[request_id] - arrival_times[request_id]
        for request_id in requests
    ]

    generated_lengths = {}
    all_outputs_valid = True
    total_generated_tokens = 0

    vocab_size = model.config.vocab_size

    for request_id, request in requests.items():
        generated = tuple(
            int(token)
            for token in request.generated_token_ids
        )

        generated_lengths[request_id] = len(generated)

        valid = (
            0 < len(generated) <= MAX_NEW_TOKENS
            and all(
                0 <= token < vocab_size
                for token in generated
            )
        )

        if not valid:
            all_outputs_valid = False

        total_generated_tokens += len(generated)

    if not all_outputs_valid:
        raise AssertionError(
            "One or more requests produced invalid output."
        )

    cache_stats = manager.get_stats()

    if cache_stats.active_sequences != 0:
        raise RuntimeError(
            "KV cache sequences were not released after completion."
        )

    if allocator.allocated_count != 0:
        raise RuntimeError(
            "Physical KV blocks were not released after completion."
        )

    if active_request_ids:
        raise RuntimeError(
            f"Requests remain active: {active_request_ids}"
        )

    peak_memory = None
    incremental_peak_memory = None

    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device)

        incremental_peak_memory = max(
            0,
            peak_memory - baseline_memory,
        )

    return {
        "run": run_number,
        "total_requests": TOTAL_REQUESTS,
        "completed_requests": len(completion_times),
        "failed_requests": 0,
        "generated_tokens": total_generated_tokens,
        "total_latency_seconds": total_latency,
        "aggregate_throughput_tokens_per_second": (
            total_generated_tokens / total_latency
        ),
        "ttft_p50_seconds": statistics.median(ttft_values),
        "ttft_p95_seconds": percentile(ttft_values, 95),
        "request_latency_p50_seconds": statistics.median(
            request_latencies
        ),
        "request_latency_p95_seconds": percentile(
            request_latencies,
            95,
        ),
        "max_active_requests": peak_active_requests,
        "max_prefill_batch_size": max(
            prefill_batch_sizes,
            default=0,
        ),
        "max_decode_batch_size": max(
            decode_batch_sizes,
            default=0,
        ),
        "iteration_count": iteration_count,
        "all_outputs_valid": all_outputs_valid,
        "generated_lengths": generated_lengths,
        "peak_gpu_memory_bytes": peak_memory,
        "incremental_peak_gpu_memory_bytes": incremental_peak_memory,
        "paged_cache_reserved_memory_bytes": (
            cache_stats.reserved_memory_bytes
        ),
        "max_allocated_blocks": peak_allocated_blocks,
    }


def run_staggered_benchmark(
    model: Any,
    tokenizer: Any,
    output_directory: str = "results/phase5",
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This benchmark requires a CUDA GPU."
        )

    model.eval()

    device = next(model.parameters()).device

    if device.type != "cuda":
        raise RuntimeError("Model must be loaded on CUDA.")

    validate_schedule()

    print("Model:", MODEL_ID)
    print("GPU:", torch.cuda.get_device_name(device))
    print("Dtype:", next(model.parameters()).dtype)
    print("Total requests:", TOTAL_REQUESTS)
    print("Arrival schedule:", ARRIVAL_SCHEDULE)
    print("Maximum generated tokens per request:", MAX_NEW_TOKENS)
    print("Warmup runs:", WARMUP_RUNS)
    print("Measured runs:", MEASURED_RUNS)

    for warmup in range(WARMUP_RUNS):
        print(f"\nWarmup {warmup + 1}/{WARMUP_RUNS}")

        run_staggered_trial(
            model=model,
            tokenizer=tokenizer,
            run_number=-(warmup + 1),
        )

    all_results = []

    for run_number in range(1, MEASURED_RUNS + 1):
        result = run_staggered_trial(
            model=model,
            tokenizer=tokenizer,
            run_number=run_number,
        )

        all_results.append(result)

        print(
            f"\nRun {run_number}/{MEASURED_RUNS} | "
            f"Requests={result['completed_requests']} | "
            f"Tokens={result['generated_tokens']} | "
            f"Throughput="
            f"{result['aggregate_throughput_tokens_per_second']:.2f} tok/s | "
            f"TTFT P50={result['ttft_p50_seconds']:.3f}s | "
            f"TTFT P95={result['ttft_p95_seconds']:.3f}s | "
            f"Latency P50="
            f"{result['request_latency_p50_seconds']:.3f}s | "
            f"Latency P95="
            f"{result['request_latency_p95_seconds']:.3f}s | "
            f"Peak active={result['max_active_requests']} | "
            f"Peak KV blocks={result['max_allocated_blocks']} | "
            f"Valid={result['all_outputs_valid']}"
        )

    output_path = Path(output_directory)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = output_path / "staggered_benchmark_results.csv"
    json_path = output_path / "staggered_benchmark_summary.json"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_results)

    def values(key: str) -> list[float]:
        return [float(row[key]) for row in all_results]

    summary = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(device),
        "dtype": str(next(model.parameters()).dtype),
        "total_requests": TOTAL_REQUESTS,
        "arrival_schedule": {
            str(key): list(value)
            for key, value in ARRIVAL_SCHEDULE.items()
        },
        "max_new_tokens_per_request": MAX_NEW_TOKENS,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "median_aggregate_throughput_tokens_per_second": (
            statistics.median(
                values("aggregate_throughput_tokens_per_second")
            )
        ),
        "median_ttft_p50_seconds": statistics.median(
            values("ttft_p50_seconds")
        ),
        "median_ttft_p95_seconds": statistics.median(
            values("ttft_p95_seconds")
        ),
        "median_request_latency_p50_seconds": statistics.median(
            values("request_latency_p50_seconds")
        ),
        "median_request_latency_p95_seconds": statistics.median(
            values("request_latency_p95_seconds")
        ),
        "max_active_requests": max(
            row["max_active_requests"] for row in all_results
        ),
        "max_prefill_batch_size": max(
            row["max_prefill_batch_size"] for row in all_results
        ),
        "max_decode_batch_size": max(
            row["max_decode_batch_size"] for row in all_results
        ),
        "max_allocated_blocks": max(
            row["max_allocated_blocks"] for row in all_results
        ),
        "all_outputs_valid": all(
            row["all_outputs_valid"] for row in all_results
        ),
        "results": all_results,
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print("\n========== STAGGERED BENCHMARK SUMMARY ==========")
    print(
        "Median aggregate throughput:",
        f"{summary['median_aggregate_throughput_tokens_per_second']:.2f} tok/s",
    )
    print(
        "Median TTFT P50:",
        f"{summary['median_ttft_p50_seconds']:.3f}s",
    )
    print(
        "Median TTFT P95:",
        f"{summary['median_ttft_p95_seconds']:.3f}s",
    )
    print(
        "Median request latency P50:",
        f"{summary['median_request_latency_p50_seconds']:.3f}s",
    )
    print(
        "Median request latency P95:",
        f"{summary['median_request_latency_p95_seconds']:.3f}s",
    )
    print("Peak active requests:", summary["max_active_requests"])
    print("Peak KV blocks:", summary["max_allocated_blocks"])
    print("All outputs valid:", summary["all_outputs_valid"])

    print("\nSaved:", csv_path)
    print("Saved:", json_path)

    return summary
