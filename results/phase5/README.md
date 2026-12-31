
# Phase 5 — Benchmarking, Profiling and Performance Evaluation

## 1. Overview

Phase 5 establishes a reproducible benchmarking and profiling framework for evaluating the custom LLM inference engine.

The objective is to measure inference performance, compare the custom implementation against Hugging Face Transformers, validate output correctness, and understand how the engine behaves under concurrent and staggered request workloads.

This phase focuses on answering five questions:

1. How does the custom inference engine compare with Hugging Face generation?
2. What are the latency and throughput characteristics of inference?
3. How does aggregate throughput change as request concurrency increases?
4. Can the engine process requests arriving at different times while earlier requests are still running?
5. What are the memory and correctness characteristics of these workloads?

The experiments cover single-request inference, concurrent request processing, and staggered request admission.

**Important:** The results are experimental measurements from the current implementation. They do not establish production-level performance or superiority over optimized inference frameworks.

---

## 2. Experimental Environment

The GPU benchmarks were conducted using the following configuration.

| Configuration | Value |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| GPU | NVIDIA Tesla T4 |
| Inference dtype | `torch.float16` |
| Maximum generated tokens per request | 100 |
| Warmup runs | 1 |
| Measured repetitions | 5 |
| Decoding strategy | Greedy decoding |
| KV cache implementation | Custom paged KV cache for continuous batching experiments |

The same model and GPU configuration were used for the benchmark experiments to keep comparisons consistent.

---

## 3. Benchmarking Infrastructure

The benchmarking framework was implemented under:

```text
src/benchmarks/
├── config.py
├── workloads.py
├── metrics.py
├── hf_baseline.py
├── engine_benchmark.py
├── benchmark_suite.py
├── reporter.py
├── concurrent_benchmark.py
└── staggered_benchmark.py
```

### 3.1 Benchmark Configuration

`config.py`

Defines a reusable benchmark configuration containing:

- Model identifier
- Maximum generation length
- Warmup count
- Measurement repetition count
- Execution device
- Output verification setting

The configuration is validated to prevent invalid benchmark parameters.

### 3.2 Workload Definitions

`workloads.py`

Defines fixed benchmark prompts using the `BenchmarkPrompt` data structure.

The initial workload set contains three prompts:

- KV cache workload
- Continuous batching workload
- Inference architecture workload

These prompts provide repeatable inputs for comparing implementations.

**Note:** The workload named `continuous_batching` in this initial benchmark suite is a single-prompt workload. It is not itself a concurrent batching experiment. Actual concurrent batching is evaluated separately in Section 7.

### 3.3 Metrics Collection

`metrics.py`

Implements metric validation and aggregation.

The benchmark framework collects or derives:

- Total generation latency
- Generated token count
- Throughput in tokens per second
- Median latency
- P95 latency
- Inter-token latency (ITL)
- Peak GPU memory usage
- Output correctness

The metrics aggregation utilities use measured runs rather than warmup runs.

### 3.4 Hugging Face Baseline

`hf_baseline.py`

Implements the Hugging Face reference runner.

It measures:

- End-to-end generation latency
- Generated token count
- Throughput
- GPU memory usage
- Per-token timing diagnostics

The Hugging Face implementation serves as the reference for correctness and performance comparisons.

### 3.5 Custom Engine Benchmark

`engine_benchmark.py`

Measures the custom inference engine using the same model, inputs, and generation configuration.

This allows the custom implementation to be evaluated against the Hugging Face baseline.

### 3.6 Benchmark Suite

`benchmark_suite.py`

Coordinates the benchmark process.

The suite:

1. Tokenizes the benchmark prompt.
2. Executes warmup runs.
3. Runs measured Hugging Face and custom-engine trials.
4. Alternates the execution order of measured implementations.
5. Compares generated token IDs.
6. Aggregates the results.

Alternating measured execution order helps reduce systematic ordering effects.

### 3.7 Result Reporting

`reporter.py`

Exports benchmark results into:

- CSV files containing individual run results
- JSON files containing structured summaries
- Markdown reports containing comparisons and findings

This makes the experiments easier to reproduce, inspect, and compare.

---

## 4. Single-Request Baseline Benchmark

The first experiment compares Hugging Face generation with the custom inference engine.

Three fixed workloads were evaluated.

Each workload used:

- One warmup run
- Five measured repetitions
- A maximum of 100 generated tokens
- Greedy decoding
- Exact generated-token comparison

### 4.1 Results

| Workload | Implementation | Median latency (s) | P95 latency (s) | Throughput (tokens/s) |
|---|---|---:|---:|---:|
| KV cache | Hugging Face | 3.5616 | 3.5953 | 28.07 |
| KV cache | Custom engine | 3.5846 | 3.6085 | 27.90 |
| Continuous batching prompt | Hugging Face | 3.5282 | 3.5828 | 28.22 |
| Continuous batching prompt | Custom engine | 3.5620 | 3.6372 | 28.01 |
| Inference architecture | Hugging Face | 3.5493 | 3.5935 | 28.19 |
| Inference architecture | Custom engine | 3.5627 | 3.5936 | 28.09 |

### 4.2 Performance Comparison

The custom engine was slightly slower than Hugging Face in all three workloads.

| Workload | Custom-engine latency change | Custom-engine throughput change |
|---|---:|---:|
| KV cache | +0.65% | -0.61% |
| Continuous batching prompt | +0.96% | -0.73% |
| Inference architecture | +0.38% | -0.36% |

Positive latency change indicates higher latency for the custom engine. Negative throughput change indicates lower throughput.

### 4.3 GPU Memory

The observed GPU memory figures were approximately:

| Workload | Hugging Face peak memory | Custom engine peak memory |
|---|---:|---:|
| KV cache | 6.192 GB | 6.195 GB |
| Continuous batching prompt | 6.193 GB | 6.196 GB |
| Inference architecture | 6.193 GB | 6.197 GB |

The incremental peak allocation measurements were approximately:

- Hugging Face: 6.05–6.25 MB
- Custom engine: 9.18–10.60 MB

The custom implementation showed slightly higher incremental peak allocation in these runs.

These measurements should not be interpreted as total model memory requirements. The model was already loaded when incremental peak allocation was measured.

### 4.4 Correctness

All 30 measured benchmark pairs produced matching generated token IDs.

This establishes that the custom engine reproduced the Hugging Face greedy outputs for these tested prompts and configurations.

### 4.5 Findings

- The custom engine achieved similar single-request performance to Hugging Face.
- No single-request throughput improvement was demonstrated.
- The custom implementation had slightly higher measured incremental GPU allocation.
- Exact output matching was maintained across the measured runs.

The primary achievement of this experiment is a repeatable correctness and performance comparison, not a speedup.

Results:

```text
benchmark_report.md
benchmark_results.csv
benchmark_summary.json
```

---

## 5. Latency and Throughput Metrics

The benchmarking framework distinguishes between end-to-end measurements and token-level diagnostics.

### 5.1 End-to-End Latency

Measures the time taken by a generation operation from the start of generation to completion.

This includes the model's prefill and decode work.

### 5.2 Time to First Token (TTFT)

Measures the time required to produce the first generated token after a request begins processing.

TTFT is important for interactive applications because it influences perceived responsiveness.

### 5.3 Inter-Token Latency (ITL)

Measures the time between successive generated tokens.

ITL helps characterize decode behavior after the first token.

### 5.4 Throughput

Throughput is measured as:

```text
Throughput = Total generated tokens / Total elapsed time
```

For concurrent experiments, aggregate throughput includes tokens generated across all requests.

### 5.5 GPU Memory

The benchmark framework tracks peak GPU memory allocation and, where applicable, incremental peak allocation.

The concurrent experiments also record the configured paged-cache reservation and attempted peak block-usage measurements.

**Measurement consideration:** GPU memory allocation, reserved memory, and the memory occupied by the paged KV cache are different quantities. They should not be treated as interchangeable.

---

## 6. Concurrent Benchmark

### 6.1 Objective

The single-request benchmark does not reveal how the engine behaves when multiple requests are processed together.

The concurrent benchmark evaluates the `ContinuousBatchingEngine` with different numbers of simultaneous requests.

Concurrency levels:

```python
CONCURRENCY_LEVELS = (1, 2, 4, 8)
```

Each request generates up to 100 tokens.

The experiment uses:

- One warmup run per concurrency level
- Five measured runs per concurrency level
- Fixed benchmark prompts
- A custom paged KV cache
- Hugging Face batched generation as the correctness reference

All requests are submitted before the measured execution begins.

### 6.2 Results

| Concurrency | Requests | Generated tokens | Median aggregate throughput | Median completion time |
|---:|---:|---:|---:|---:|
| 1 | 1 | 100 | 15.21 tokens/s | 6.574 s |
| 2 | 2 | 200 | 22.24 tokens/s | 8.991 s |
| 4 | 4 | 400 | 29.05 tokens/s | 13.767 s |
| 8 | 8 | 800 | 33.79 tokens/s | 23.673 s |

### 6.3 Throughput Scaling

The aggregate throughput increased with concurrency.

| Concurrency | Median throughput | Speedup over concurrency 1 |
|---:|---:|---:|
| 1 | 15.21 tokens/s | 1.00x |
| 2 | 22.24 tokens/s | 1.46x |
| 4 | 29.05 tokens/s | 1.91x |
| 8 | 33.79 tokens/s | 2.22x |

At concurrency 8, aggregate throughput reached approximately 2.22 times the concurrency-1 throughput.

The scaling is sublinear.

Increasing concurrency improves total token production, but the GPU does not deliver a proportional throughput increase for every additional request.

### 6.4 Batch Behavior

The maximum observed decode batch sizes were:

| Configured concurrency | Maximum decode batch size |
|---:|---:|
| 1 | 1 |
| 2 | 2 |
| 4 | 4 |
| 8 | 8 |

The experiment confirms that the engine formed decode batches corresponding to the tested concurrency levels.

### 6.5 Correctness

All 20 measured runs matched the Hugging Face batched reference outputs.

Each request completed successfully, and no failed requests were reported.

Using batched Hugging Face references is important because FP16 numerical behavior can differ between different batch shapes. A separately executed single-request reference may not always reproduce the same output as a batched execution.

### 6.6 Findings

- Aggregate throughput increased as concurrency increased.
- The highest measured throughput was 33.79 tokens/s at concurrency 8.
- The concurrency-8 result represented approximately 2.22x the concurrency-1 throughput.
- The maximum decode batch size reached 8.
- All measured outputs matched the batched Hugging Face reference.
- Total completion time increased as more requests were processed together.

The experiment demonstrates throughput scaling under a fixed simultaneous-request workload. It does not establish that individual requests become faster.

Results:

```text
concurrent_benchmark_results.csv
concurrent_benchmark_summary.json
```

### 6.7 Concurrent Benchmark Measurement Limitations

Two measurement limitations must be considered when interpreting the raw results.

**Request latency percentiles**

The concurrent benchmark records completion timestamps at iteration-level granularity.

Requests completing during the same scheduler iteration can receive effectively identical timestamps. Consequently, the reported P50 and P95 request latency values are identical in the current summary.

These values should not be interpreted as a finely resolved per-request latency distribution.

**Peak allocated KV blocks**

The uploaded concurrent benchmark JSON reports:

```text
max_allocated_blocks = 0
```

for every concurrency level.

This field was not correctly sampled during execution. It must not be interpreted as evidence that the engine used zero KV blocks.

The actual peak block usage for the concurrent benchmark remains unverified by this metric.

---

## 7. Staggered Request Arrival Benchmark

### 7.1 Objective

The simultaneous concurrency benchmark submits all requests before execution.

A separate experiment was implemented to evaluate the engine when requests arrive at different points while earlier requests are still being processed.

This tests request admission and continuous batching behavior under a more dynamic workload.

### 7.2 Arrival Schedule

Eight requests were divided into four cohorts.

| Scheduler iteration | Requests admitted |
|---:|---|
| 0 | Request 0, Request 1 |
| 5 | Request 2, Request 3 |
| 10 | Request 4, Request 5 |
| 15 | Request 6, Request 7 |

The schedule is based on scheduler iterations, not wall-clock arrival times.

### 7.3 Experimental Configuration

| Configuration | Value |
|---|---|
| Total requests | 8 |
| Maximum generated tokens per request | 100 |
| Total expected generated tokens | 800 |
| Warmup runs | 1 |
| Measured runs | 5 |
| GPU | Tesla T4 |
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| Data type | FP16 |

### 7.4 Results

| Metric | Result |
|---|---:|
| Completed requests | 8 |
| Failed requests | 0 |
| Generated tokens | 800 |
| Median aggregate throughput | 32.40 tokens/s |
| Median TTFT P50 | 0.152 s |
| Median TTFT P95 | 0.183 s |
| Median request latency P50 | 23.032 s |
| Median request latency P95 | 23.384 s |
| Maximum active requests | 8 |
| Maximum prefill batch size | 2 |
| Maximum decode batch size | 8 |
| Peak allocated KV blocks | 54 |
| Output validity | Passed |

### 7.5 Individual Measured Runs

| Run | Throughput (tokens/s) | TTFT P50 (s) | TTFT P95 (s) | Request latency P50 (s) | Request latency P95 (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 32.90 | 0.152 | 0.185 | 22.670 | 22.995 |
| 2 | 32.52 | 0.149 | 0.182 | 22.941 | 23.275 |
| 3 | 32.40 | 0.151 | 0.192 | 23.032 | 23.384 |
| 4 | 31.88 | 0.155 | 0.181 | 23.402 | 23.744 |
| 5 | 31.43 | 0.163 | 0.183 | 23.729 | 24.048 |

### 7.6 Comparison with Simultaneous Concurrency 8

| Metric | Simultaneous concurrency 8 | Staggered arrival |
|---|---:|---:|
| Requests | 8 | 8 |
| Generated tokens | 800 | 800 |
| Median aggregate throughput | 33.79 tokens/s | 32.40 tokens/s |
| Maximum decode batch size | 8 | 8 |

The staggered experiment achieved approximately 95.9% of the simultaneous concurrency-8 throughput.

This is approximately a 4.1% lower aggregate throughput.

### 7.7 Findings

- All eight staggered requests completed successfully.
- No failed requests were reported.
- New requests were admitted while previously admitted requests were still being processed.
- The maximum active request count reached eight.
- The maximum decode batch size reached eight.
- The peak allocated KV block count recorded by this experiment was 54.
- Aggregate throughput remained close to the simultaneous concurrency-8 result.

The results provide evidence that the engine can process staggered request admission while maintaining concurrent decoding.

### 7.8 Measurement Limitations

The arrival schedule is expressed in scheduler iterations rather than actual elapsed wall-clock time.

TTFT and completion timestamps are captured after engine iterations. The resulting latency measurements therefore have iteration-level timing granularity.

The `all_outputs_valid` check verifies the experiment's output validity conditions, including generated lengths and token ID validity. It is not equivalent to exact output matching against Hugging Face.

This experiment is an in-process scheduler benchmark, not an HTTP serving benchmark with real network request arrivals.

Results:

```text
staggered_benchmark_results.csv
staggered_benchmark_summary.json
```

---

## 8. Overall Findings Across Phase 5

The experiments provide several useful conclusions.

### 8.1 Correctness

- The baseline benchmark produced exact output matches across all 30 measured comparisons.
- The concurrent benchmark produced exact output matches across all 20 measured runs.
- The staggered benchmark passed its output validity checks across all five measured runs.

The baseline and concurrent experiments provide direct token-level correctness evidence against Hugging Face references.

### 8.2 Single-Request Performance

The custom engine achieved performance close to Hugging Face, but was slightly slower in the measured baseline workloads.

No single-request throughput improvement was demonstrated.

### 8.3 Concurrent Throughput

Aggregate throughput increased with concurrency:

```text
Concurrency 1: 15.21 tokens/s
Concurrency 2: 22.24 tokens/s
Concurrency 4: 29.05 tokens/s
Concurrency 8: 33.79 tokens/s
```

The engine demonstrated approximately 2.22x aggregate throughput scaling between concurrency 1 and concurrency 8.

### 8.4 Staggered Admission

The staggered workload reached 32.40 tokens/s, approximately 95.9% of the simultaneous concurrency-8 throughput.

This demonstrates that the engine can admit requests over multiple scheduler iterations while processing existing requests.

### 8.5 Memory Observations

The baseline benchmark showed slightly higher incremental peak GPU allocation for the custom engine.

The staggered benchmark recorded a peak of 54 allocated KV blocks.

The concurrent benchmark's peak block metric is invalid in the uploaded results and requires correction before it can be used for memory comparisons.

### 8.6 What Has Not Been Demonstrated

Phase 5 does not establish:

- Faster single-request inference than Hugging Face.
- Better performance than vLLM or other optimized serving engines.
- Production HTTP serving performance.
- Network-level request latency.
- Production-grade scheduling under real-time arrivals.
- Accurate concurrent peak KV block usage from the currently uploaded concurrent results.
- Multi-GPU scaling.
- A fused or hardware-optimized PagedAttention implementation.

These are separate engineering and evaluation milestones.

---

## 9. Reproducibility and Result Files

The raw experiment outputs and summaries are stored alongside this report.

```text
results/
└── phase5/
    ├── README.md
    │
    ├── benchmark_report.md
    ├── benchmark_results.csv
    ├── benchmark_summary.json
    │
    ├── concurrent_benchmark_results.csv
    ├── concurrent_benchmark_summary.json
    │
    ├── staggered_benchmark_results.csv
    └── staggered_benchmark_summary.json
```

### Result File Descriptions

| File | Description |
|---|---|
| `benchmark_report.md` | Baseline comparison report |
| `benchmark_results.csv` | Individual baseline benchmark measurements |
| `benchmark_summary.json` | Structured baseline summary |
| `concurrent_benchmark_results.csv` | Individual concurrency experiment measurements |
| `concurrent_benchmark_summary.json` | Aggregated concurrency results |
| `staggered_benchmark_results.csv` | Individual staggered-arrival measurements |
| `staggered_benchmark_summary.json` | Aggregated staggered-arrival results |

The CSV and JSON files preserve the measured outputs for further analysis and future comparisons.

---

## 10. Phase 5 Conclusion

Phase 5 establishes the benchmarking and profiling foundation for the LLM inference engine.

The implementation now supports repeatable comparisons against Hugging Face, token-level correctness checks, performance measurement, and structured benchmark reporting.

The experiments show that:

1. The custom engine produces matching outputs in the tested baseline and concurrent workloads.
2. Single-request performance is close to Hugging Face, although slightly slower in the measured cases.
3. Aggregate throughput increases with concurrency, reaching 33.79 tokens/s at concurrency 8.
4. Staggered request admission achieves 32.40 tokens/s while processing eight requests.
5. Further work is required to improve measurement precision and validate memory behavior under concurrency.

The most important outcome is a measured foundation from which future optimizations can be evaluated rather than relying on assumptions about performance.

---

## 11. Next Phase — Phase 6: Quantization

The next phase focuses on reducing model memory requirements and evaluating the performance and output-quality trade-offs of quantized inference.

Planned work:

- Establish an FP16 reference.
- Implement or integrate INT8 weight quantization.
- Implement or integrate INT4 weight quantization.
- Compare model memory requirements.
- Measure inference latency and throughput.
- Evaluate output-quality differences.
- Compare quantized inference against the FP16 reference.

The goal is to understand how quantization affects the memory, performance, and correctness characteristics of the inference engine.
