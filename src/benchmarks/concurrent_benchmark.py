
from __future__ import annotations

import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from src.engine.continuous_batching_engine import ContinuousBatchingEngine
from src.memory.block_allocator import BlockAllocator
from src.memory.kv_cache_config import KVCacheConfig
from src.memory.paged_cache_manager import PagedCacheManager
from src.memory.paged_kv_cache import PagedKVCache
from src.scheduler.admission_controller import AdmissionController
from src.scheduler.iteration_scheduler import IterationScheduler
from src.scheduler.request import Request


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

CONCURRENCY_LEVELS = (1, 2, 4, 8)
MAX_NEW_TOKENS = 100
WARMUP_RUNS = 1
MEASURED_RUNS = 5

BLOCK_SIZE = 16
NUM_BLOCKS = 256
MAX_SEQUENCE_LENGTH = 256

PROMPTS = [
    "Explain how a transformer language model generates text.",
    "Explain the purpose of a key value cache in LLM inference.",
    "Describe the difference between prefill and decode.",
    "Explain continuous batching in language model serving.",
    "What are the main challenges in optimizing GPU memory usage?",
    "Explain why autoregressive generation is sequential.",
    "Describe how paged attention manages KV cache memory.",
    "Explain the importance of measuring inference throughput.",
]


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot calculate percentile of empty values.")

    if not 0 <= percentile_value <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )


def get_eos_token_ids(tokenizer: Any) -> set[int]:
    eos = tokenizer.eos_token_id

    if eos is None:
        raise ValueError("Tokenizer must define eos_token_id.")

    if isinstance(eos, int):
        return {eos}

    return {int(token) for token in eos}


def prepare_prompts(
    tokenizer: Any,
    concurrency: int,
) -> list[tuple[str, tuple[int, ...]]]:
    if concurrency <= 0:
        raise ValueError("Concurrency must be positive.")

    if concurrency > len(PROMPTS):
        raise ValueError(
            f"Maximum supported concurrency is {len(PROMPTS)}."
        )

    selected = PROMPTS[:concurrency]

    encoded = []

    for prompt in selected:
        result = tokenizer(
            prompt,
            add_special_tokens=True,
            return_tensors="pt",
        )

        token_ids = tuple(
            int(token)
            for token in result["input_ids"][0].tolist()
        )

        if not token_ids:
            raise ValueError(
                "A benchmark prompt tokenized to zero tokens."
            )

        encoded.append((prompt, token_ids))

    return encoded


def generate_hf_reference(
    model: Any,
    tokenizer: Any,
    prompt_token_ids: tuple[int, ...],
    device: torch.device,
) -> tuple[int, ...]:
    input_ids = torch.tensor(
        [prompt_token_ids],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.ones_like(input_ids)

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_token_id,
        )

    generated = output[0, input_ids.shape[1]:].tolist()

    return tuple(int(token) for token in generated)


def generate_hf_batched_references(
    model: Any,
    tokenizer: Any,
    encoded_prompts: list[tuple[str, tuple[int, ...]]],
    device: torch.device,
) -> dict[str, tuple[int, ...]]:
    """
    Generate HF reference outputs for the complete request batch.

    Uses left padding and the same generation configuration as the
    continuous batching benchmark.
    """
    if not encoded_prompts:
        raise ValueError("At least one prompt is required.")

    prompt_token_ids = [
        token_ids for _, token_ids in encoded_prompts
    ]

    lengths = [len(ids) for ids in prompt_token_ids]
    max_prompt_length = max(lengths)

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    if pad_token_id is None:
        raise ValueError(
            "Tokenizer must define a pad or EOS token."
        )

    input_ids = torch.tensor(
        [
            [pad_token_id] * (max_prompt_length - len(ids))
            + list(ids)
            for ids in prompt_token_ids
        ],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.tensor(
        [
            [0] * (max_prompt_length - len(ids))
            + [1] * len(ids)
            for ids in prompt_token_ids
        ],
        dtype=torch.long,
        device=device,
    )

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_token_id,
        )

    generated_batch = output[:, max_prompt_length:]

    eos_token_ids = get_eos_token_ids(tokenizer)

    references = {}

    for index, generated_row in enumerate(generated_batch):
        generated = [
            int(token)
            for token in generated_row.tolist()
        ]

        # Preserve the first EOS token and remove subsequent padding.
        for token_index, token in enumerate(generated):
            if token in eos_token_ids:
                generated = generated[:token_index + 1]
                break

        references[f"request-{index}"] = tuple(generated)

    return references


def create_engine(
    model: Any,
    tokenizer: Any,
    concurrency: int,
    max_prompt_length: int,
):
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    max_sequence_length = max(
        MAX_SEQUENCE_LENGTH,
        max_prompt_length + MAX_NEW_TOKENS,
    )

    config = KVCacheConfig(
        num_layers=model.config.num_hidden_layers,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=(
            model.config.hidden_size
            // model.config.num_attention_heads
        ),
        dtype_bytes=torch.empty(
            (),
            dtype=dtype,
        ).element_size(),
        max_batch_size=concurrency,
        max_sequence_length=max_sequence_length,
    )

    allocator = BlockAllocator(
        num_blocks=NUM_BLOCKS,
        block_size=BLOCK_SIZE,
    )

    cache = PagedKVCache(
        config=config,
        allocator=allocator,
        device=device,
        dtype=dtype,
    )

    manager = PagedCacheManager(
        config=config,
        allocator=allocator,
        cache=cache,
    )

    admission = AdmissionController(
        max_active_requests=concurrency,
        max_reserved_tokens=(
            concurrency * max_sequence_length
        ),
    )

    scheduler = IterationScheduler(
        admission_controller=admission,
        max_prefill_requests_per_iteration=concurrency,
    )

    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=tokenizer,
        cache_manager=manager,
        scheduler=scheduler,
        pad_token_id=(
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        eos_token_ids=get_eos_token_ids(tokenizer),
        device=device,
    )

    return engine, manager, allocator


def run_trial(
    model: Any,
    tokenizer: Any,
    concurrency: int,
    run_number: int,
) -> dict[str, Any]:
    if concurrency not in CONCURRENCY_LEVELS:
        raise ValueError(
            f"Unsupported concurrency: {concurrency}"
        )

    device = next(model.parameters()).device

    encoded_prompts = prepare_prompts(
        tokenizer,
        concurrency,
    )

    max_prompt_length = max(
        len(token_ids)
        for _, token_ids in encoded_prompts
    )

    # Generate HF references outside the timed interval.
    references = generate_hf_batched_references(
        model=model,
        tokenizer=tokenizer,
        encoded_prompts=encoded_prompts,
        device=device,
    )

    engine, manager, allocator = create_engine(
        model=model,
        tokenizer=tokenizer,
        concurrency=concurrency,
        max_prompt_length=max_prompt_length,
    )

    requests = {}

    for index, (_, token_ids) in enumerate(encoded_prompts):
        request_id = f"request-{index}"

        request = Request(
            request_id=request_id,
            prompt_token_ids=token_ids,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        admitted = engine.submit(request)

        if not admitted:
            raise RuntimeError(
                f"Request admission failed: {request_id}"
            )

        requests[request_id] = request

    if allocator.allocated_count != 0:
        raise RuntimeError(
            "Physical KV blocks were allocated before execution."
        )

    torch.cuda.synchronize(device)

    baseline_memory = None

    if device.type == "cuda":
        baseline_memory = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    completion_times = {}
    prefill_batch_sizes = []
    decode_batch_sizes = []

    iteration_count = 0

    # Initialize and track peak physical KV block usage.
    peak_allocated_blocks = allocator.allocated_count

    while engine.scheduler.active_requests:
        iteration = engine.run_iteration()
        iteration_count += 1

        # Track peak allocation after every engine iteration.
        peak_allocated_blocks = max(
            peak_allocated_blocks,
            allocator.allocated_count,
        )

        if iteration.prefill_request_ids:
            prefill_batch_sizes.append(
                len(iteration.prefill_request_ids)
            )

        if iteration.decode_request_ids:
            decode_batch_sizes.append(
                len(iteration.decode_request_ids)
            )

        # Iteration-level completion timestamp.
        # Multiple requests completing in the same iteration receive
        # the same timestamp.
        now = time.perf_counter()

        for request_id in iteration.completed_request_ids:
            completion_times[request_id] = now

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
                "Scheduler made no progress while requests "
                "remained active."
            )

    torch.cuda.synchronize(device)

    end = time.perf_counter()

    total_latency = end - start

    if len(completion_times) != concurrency:
        raise RuntimeError(
            "Not all requests reported completion. "
            f"Completed={len(completion_times)}, "
            f"expected={concurrency}."
        )

    request_latencies = [
        completion_times[request_id] - start
        for request_id in requests
    ]

    total_generated_tokens = 0
    exact_matches = {}

    for request_id, request in requests.items():
        generated = tuple(
            int(token)
            for token in request.generated_token_ids
        )

        reference = references[request_id]

        exact_matches[request_id] = generated == reference

        total_generated_tokens += len(generated)

    all_outputs_match = all(exact_matches.values())

    if not all_outputs_match:
        mismatches = [
            request_id
            for request_id, matched in exact_matches.items()
            if not matched
        ]

        raise AssertionError(
            f"HF output mismatch for requests: {mismatches}"
        )

    peak_memory = None
    incremental_peak_memory = None

    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device)

        incremental_peak_memory = max(
            0,
            peak_memory - baseline_memory,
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

    return {
        "run": run_number,
        "concurrency": concurrency,
        "completed_requests": concurrency,
        "failed_requests": 0,
        "generated_tokens": total_generated_tokens,
        "total_latency_seconds": total_latency,
        "aggregate_throughput_tokens_per_second": (
            total_generated_tokens / total_latency
        ),
        "request_latency_p50_seconds": statistics.median(
            request_latencies
        ),
        "request_latency_p95_seconds": percentile(
            request_latencies,
            95,
        ),
        "max_prefill_batch_size": max(
            prefill_batch_sizes,
            default=0,
        ),
        "max_decode_batch_size": max(
            decode_batch_sizes,
            default=0,
        ),
        "iteration_count": iteration_count,
        "all_outputs_match": all_outputs_match,
        "peak_gpu_memory_bytes": peak_memory,
        "incremental_peak_gpu_memory_bytes": (
            incremental_peak_memory
        ),
        "paged_cache_reserved_memory_bytes": (
            cache_stats.reserved_memory_bytes
        ),
        "max_allocated_blocks": peak_allocated_blocks,
    }


def run_concurrent_benchmark(
    model: Any,
    tokenizer: Any,
    output_directory: str = "results/phase5",
):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This benchmark is intended to run on a CUDA GPU."
        )

    model.eval()

    device = next(model.parameters()).device

    if device.type != "cuda":
        raise RuntimeError("Model must be loaded on CUDA.")

    print("Model:", MODEL_ID)
    print("GPU:", torch.cuda.get_device_name(device))
    print("Dtype:", next(model.parameters()).dtype)
    print("Concurrency levels:", CONCURRENCY_LEVELS)
    print("Maximum generated tokens per request:", MAX_NEW_TOKENS)
    print("Warmup runs:", WARMUP_RUNS)
    print("Measured runs:", MEASURED_RUNS)

    all_results = []

    for concurrency in CONCURRENCY_LEVELS:
        print(
            f"\n========== CONCURRENCY {concurrency} =========="
        )

        for warmup in range(WARMUP_RUNS):
            print(
                f"Warmup {warmup + 1}/{WARMUP_RUNS}"
            )

            run_trial(
                model=model,
                tokenizer=tokenizer,
                concurrency=concurrency,
                run_number=-(warmup + 1),
            )

        for run_number in range(1, MEASURED_RUNS + 1):
            result = run_trial(
                model=model,
                tokenizer=tokenizer,
                concurrency=concurrency,
                run_number=run_number,
            )

            all_results.append(result)

            print(
                f"Run {run_number}/{MEASURED_RUNS} | "
                f"Requests={result['completed_requests']} | "
                f"Tokens={result['generated_tokens']} | "
                f"Throughput="
                f"{result['aggregate_throughput_tokens_per_second']:.2f} tok/s | "
                f"P50="
                f"{result['request_latency_p50_seconds']:.3f}s | "
                f"P95="
                f"{result['request_latency_p95_seconds']:.3f}s | "
                f"Max decode batch="
                f"{result['max_decode_batch_size']} | "
                f"Peak KV blocks="
                f"{result['max_allocated_blocks']} | "
                f"Exact match={result['all_outputs_match']}"
            )

    output_path = Path(output_directory)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_path / "concurrent_benchmark_results.csv"
    )

    json_path = (
        output_path / "concurrent_benchmark_summary.json"
    )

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

    summaries = []

    for concurrency in CONCURRENCY_LEVELS:
        rows = [
            row
            for row in all_results
            if row["concurrency"] == concurrency
        ]

        throughputs = [
            row["aggregate_throughput_tokens_per_second"]
            for row in rows
        ]

        p50_values = [
            row["request_latency_p50_seconds"]
            for row in rows
        ]

        p95_values = [
            row["request_latency_p95_seconds"]
            for row in rows
        ]

        summaries.append({
            "concurrency": concurrency,
            "runs": len(rows),
            "median_aggregate_throughput_tokens_per_second": (
                statistics.median(throughputs)
            ),
            "mean_aggregate_throughput_tokens_per_second": (
                statistics.mean(throughputs)
            ),
            "median_request_latency_p50_seconds": (
                statistics.median(p50_values)
            ),
            "median_request_latency_p95_seconds": (
                statistics.median(p95_values)
            ),
            "max_prefill_batch_size": max(
                row["max_prefill_batch_size"]
                for row in rows
            ),
            "max_decode_batch_size": max(
                row["max_decode_batch_size"]
                for row in rows
            ),
            "max_allocated_blocks": max(
                row["max_allocated_blocks"]
                for row in rows
            ),
            "all_outputs_match": all(
                row["all_outputs_match"]
                for row in rows
            ),
        })

    report = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(device),
        "dtype": str(next(model.parameters()).dtype),
        "max_new_tokens_per_request": MAX_NEW_TOKENS,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "results": all_results,
        "summaries": summaries,
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print(
        "\n========== CONCURRENT BENCHMARK SUMMARY =========="
    )

    for summary in summaries:
        print(
            f"Concurrency {summary['concurrency']} | "
            f"Throughput="
            f"{summary['median_aggregate_throughput_tokens_per_second']:.2f} tok/s | "
            f"P50="
            f"{summary['median_request_latency_p50_seconds']:.3f}s | "
            f"P95="
            f"{summary['median_request_latency_p95_seconds']:.3f}s | "
            f"Max decode batch="
            f"{summary['max_decode_batch_size']} | "
            f"Peak KV blocks="
            f"{summary['max_allocated_blocks']} | "
            f"Correct="
            f"{summary['all_outputs_match']}"
        )

    print("\nSaved:", csv_path)
    print("Saved:", json_path)

    return report
