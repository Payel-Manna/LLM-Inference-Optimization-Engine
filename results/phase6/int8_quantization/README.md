# Phase 6.2 — INT8 Weight Quantization

## Overview

This experiment evaluates 8-bit weight quantization for `Qwen/Qwen2.5-1.5B-Instruct` using bitsandbytes and compares its inference performance and GPU memory consumption against the FP16 baseline.

The objective is to understand the practical trade-offs between model memory, inference throughput, latency, and output consistency.

This experiment uses the bitsandbytes LLM.int8() implementation. It is not a custom INT8 quantization algorithm.

## Experimental Environment

| Component | Configuration |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| GPU | NVIDIA Tesla T4 |
| GPU memory | 16 GB class |
| GPU capability | 7.5 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |
| Transformers | 5.20.2 |
| bitsandbytes | 0.51.0 |
| Quantization | INT8 (LLM.int8()) |
| Compute dtype | FP16 |
| Decoding | Greedy |
| Maximum generated tokens | 100 |
| Warmup runs | 1 per workload |
| Measured runs | 5 per workload |

## Quantization Configuration

The model was loaded using:

```python
quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
)
```

The model was loaded with GPU placement and FP16 compute configuration:

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map={"": 0},
    dtype=torch.float16,
)
```

Validation detected:

- 1,543,714,304 total parameters.
- 196 bitsandbytes `Linear8bitLt` modules.
- 197 remaining `torch.nn.Linear` modules.
- Model successfully loaded on CUDA.
- Model evaluation mode enabled.

Not all model components are necessarily represented by INT8 linear modules.

## Model Loading and Memory

| Metric | INT8 |
|---|---:|
| Tokenizer loading time | 0.704 s |
| Model loading time | 3.188 s |
| GPU allocation before model loading | 1.682 GiB |
| GPU allocation after model loading | 3.347 GiB |
| Incremental model allocation | 1.665 GiB |
| GPU reserved after loading | 3.475 GiB |
| Peak GPU allocation during loading | 3.393 GiB |

The model's incremental GPU allocation was approximately 1.665 GiB.

The GPU already had 1.682 GiB allocated before model loading. Consequently, total allocation figures should not be compared directly with the clean-session FP16 baseline.

## Benchmark Methodology

Three fixed workloads were evaluated:

1. `kv_cache`
2. `continuous_batching`
3. `inference_architecture`

Each workload used:

- One warmup run.
- Five measured runs.
- Greedy decoding.
- 100 maximum generated tokens.
- GPU synchronization around timing measurements.

The following metrics were recorded:

- End-to-end latency.
- Time to first token (TTFT).
- Median inter-token latency (ITL).
- P95 inter-token latency.
- Output tokens per second.
- Peak GPU allocation.
- Incremental peak GPU allocation.

TTFT and ITL measurements use a generation streamer and therefore include instrumentation overhead. These are diagnostic measurements rather than completely uninstrumented serving measurements.

## Benchmark Results

| Workload | Median latency | P95 latency | Median throughput |
|---|---:|---:|---:|
| KV cache | 14.444 s | 14.610 s | 6.923 tok/s |
| Continuous batching | 14.382 s | 14.513 s | 6.953 tok/s |
| Inference architecture | 14.598 s | 15.277 s | 6.850 tok/s |

### TTFT and ITL

| Workload | Median TTFT | Median ITL |
|---|---:|---:|
| KV cache | 181.33 ms | 143.32 ms |
| Continuous batching | 176.76 ms | 143.44 ms |
| Inference architecture | 180.89 ms | 144.71 ms |

### Peak GPU Memory

| Workload | Peak GPU allocation | Incremental peak allocation |
|---|---:|---:|
| KV cache | 3.356 GiB | 8.60 MiB |
| Continuous batching | 3.355 GiB | 8.14 MiB |
| Inference architecture | 3.355 GiB | 7.87 MiB |

## FP16 vs INT8 Comparison

The FP16 baseline was measured separately using the same model, GPU, workloads, and generation limit.

| Metric | FP16 | INT8 |
|---|---:|---:|
| KV cache median throughput | 28.68 tok/s | 6.92 tok/s |
| KV cache median latency | 3.486 s | 14.444 s |
| KV cache median TTFT | 41.01 ms | 181.33 ms |
| Model incremental allocation | 2.876 GiB | 1.665 GiB |

### Observations

1. INT8 reduced incremental model GPU allocation by approximately 42.1% relative to the FP16 baseline.
2. INT8 throughput was substantially lower on the Tesla T4.
3. INT8 median latency for the KV cache workload was approximately 4.14 times the FP16 latency.
4. INT8 TTFT was also substantially higher.
5. Lower weight precision did not translate into faster inference in this experiment.

The results suggest that quantization overhead and hardware execution characteristics can outweigh the memory savings for this workload.

The memory comparison requires caution because the INT8 session already had GPU allocations before loading the model, unlike the clean FP16 baseline.

## Output Consistency

Five repeated greedy-generation runs were performed for each INT8 workload.

| Workload | Repeatability |
|---|---|
| KV cache | Pass |
| Continuous batching | Pass |
| Inference architecture | Pass |

All three workloads generated repeatable token sequences across the five INT8 runs.

### FP16 vs INT8 token comparison

A separate FP16 reference model was loaded and used to compare greedy-generated token sequences.

| Workload | Matching positions | Position agreement | Exact match |
|---|---:|---:|---|
| KV cache | 17/100 | 17% | No |
| Continuous batching | 25/100 | 25% | No |
| Inference architecture | 6/100 | 6% | No |

The INT8 and FP16 generated sequences were not exactly identical for any of the three prompts.

This does not independently establish poor language quality. Small numerical differences can change greedy token selection, after which autoregressive generation can diverge further.

A more comprehensive quality evaluation would require additional prompts, semantic evaluation, and task-specific metrics.

## Limitations

- The experiment evaluates one model and one GPU.
- Five measured runs per workload provide preliminary latency statistics.
- The INT8 implementation relies on bitsandbytes rather than a custom quantization algorithm.
- Output agreement is not a comprehensive measure of generation quality.
- GPU memory comparison is affected by different pre-existing allocations.
- No INT8 speedup was demonstrated.
- The benchmark is a single-request generation experiment, not a full production serving evaluation.

## Conclusion

The INT8 experiment demonstrates a significant reduction in model memory allocation, but also reveals a substantial inference performance penalty on the Tesla T4.

The results reinforce an important inference-engine engineering principle:

**Reducing model weight precision does not automatically improve inference speed.**

Quantization must be evaluated in terms of memory consumption, hardware compatibility, kernel efficiency, latency, throughput, and output quality.

The findings will be used in Phase 6.4 to compare FP16, INT8, and INT4 configurations.

## Artifacts

| File | Description |
|---|---|
| `int8_benchmark_results.csv` | Raw measurements from all 15 benchmark runs |
| `int8_benchmark_summary.json` | Aggregated metrics and experiment metadata |
| `int8_fp16_quality_comparison.csv` | FP16 versus INT8 token comparison |
| `int8_fp16_quality_comparison.json` | Machine-readable quality comparison |

## Status

- [x] INT8 environment validation
- [x] Quantized model loading
- [x] Quantized layer validation
- [x] Generation smoke test
- [x] Three-workload benchmark
- [x] Repeated-run consistency validation
- [x] GPU memory measurements
- [x] FP16 reference comparison
- [x] Benchmark artifacts saved
- [x] Experiment documented