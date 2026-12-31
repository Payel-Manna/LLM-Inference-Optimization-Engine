# Phase 6 — Model Quantization and Precision Benchmarking

## Overview

This phase evaluates the performance, GPU memory requirements, and output consistency of three model precision configurations:

- FP16 — half-precision baseline.
- INT8 — bitsandbytes 8-bit weight quantization.
- INT4 — bitsandbytes NF4 4-bit weight quantization with double quantization.

**Model:** `Qwen/Qwen2.5-1.5B-Instruct`

**Hardware:** NVIDIA Tesla T4

**Compute dtype:** FP16 for quantized configurations.

The experiments use greedy decoding and identical benchmark workloads to investigate the trade-offs between model memory consumption, inference latency, throughput, and output consistency.

## Experimental configuration

| Parameter | Configuration |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| GPU | NVIDIA Tesla T4 |
| FP16 dtype | torch.float16 |
| INT8 | bitsandbytes 8-bit |
| INT4 | bitsandbytes NF4 |
| INT4 double quantization | Enabled |
| INT4 compute dtype | FP16 |
| Maximum generated tokens | 100 |
| Warmup runs | 1 per workload |
| Measured runs | 5 per workload |
| Workloads | 3 |
| Total measured runs per precision | 15 |
| Generation | Greedy decoding |

### Benchmark workloads

1. `kv_cache`: Explains how KV caching improves autoregressive inference.
2. `continuous_batching`: Explains continuous batching and GPU utilization.
3. `inference_architecture`: Describes the architecture of an efficient inference engine.

## 1. FP16 baseline

FP16 serves as the reference configuration for performance and output comparisons.

| Metric | Result |
|---|---:|
| Model incremental GPU allocation | 2.8762 GB |
| Average workload median latency | 3.5138 s |
| Average workload median P95 latency | 3.5479 s |
| Average workload median throughput | 28.4612 tokens/s |
| Average workload median TTFT | 41.5 ms |

All three workloads completed successfully, generating 100 tokens per measured run.

## 2. INT8 weight quantization

### Configuration

Implemented using bitsandbytes and Transformers with `BitsAndBytesConfig(load_in_8bit=True)`.

### Results

| Metric | Result |
|---|---:|
| Model incremental GPU allocation | 1.6650 GB |
| Average workload median latency | 14.4749 s |
| Average workload median P95 latency | 14.8000 s |
| Average workload median throughput | 6.9088 tokens/s |
| Average workload median TTFT | 179.7 ms |

### Observations

INT8 reduced incremental model allocation compared with FP16.

However, throughput was substantially lower than both FP16 and INT4 on the Tesla T4.

This demonstrates that reducing weight precision does not automatically improve inference performance. Quantization and dequantization overhead, kernel implementation, and hardware characteristics can influence the result.

## 3. INT4 NF4 weight quantization

### Configuration

Implemented using bitsandbytes with:

- `load_in_4bit=True`
- `bnb_4bit_quant_type="nf4"`
- `bnb_4bit_compute_dtype=torch.float16`
- `bnb_4bit_use_double_quant=True`

Validation detected 196 `Linear4bit` modules and zero `Linear8bitLt` modules.

### Results

| Metric | Result |
|---|---:|
| Model incremental GPU allocation | 1.0795 GB |
| Average workload median latency | 4.8995 s |
| Average workload median P95 latency | 4.9432 s |
| Average workload median throughput | 20.4113 tokens/s |
| Average workload median TTFT | 56.8 ms |

### Observations

INT4 achieved the lowest incremental model allocation of the three configurations.

It also performed considerably better than INT8 in throughput and latency, although it remained slower than FP16.

## 4. Precision comparison

### Aggregate results

| Metric | FP16 | INT8 | INT4 |
|---|---:|---:|---:|
| Model incremental allocation (GB) | 2.8762 | 1.6650 | 1.0795 |
| Average median latency (s) | 3.5138 | 14.4749 | 4.8995 |
| Average workload median P95 (s) | 3.5479 | 14.8000 | 4.9432 |
| Average median throughput (tokens/s) | 28.4612 | 6.9088 | 20.4113 |
| Average median TTFT (ms) | 41.5 | 179.7 | 56.8 |

### Relative observations

- INT8 reduced incremental model allocation by approximately 42.1% compared with FP16.
- INT4 reduced incremental model allocation by approximately 62.5% compared with FP16.
- INT4 reduced incremental model allocation by approximately 35.2% compared with INT8.
- INT4 throughput was approximately 2.95 times INT8 throughput.
- FP16 throughput was approximately 39.4% higher than INT4 throughput.

## 5. Output consistency

Greedy decoding was used to compare quantized outputs with the FP16 reference.

### Token-position agreement

| Workload | INT8 agreement | INT4 agreement |
|---|---:|---:|
| KV cache | 17% | 4% |
| Continuous batching | 25% | 8% |
| Inference architecture | 6% | 2% |

Neither quantized configuration achieved exact token-sequence agreement with FP16.

Token-position agreement is a diagnostic of output divergence, not a complete semantic-quality metric. Autoregressive generation can amplify small differences in token probabilities into substantial sequence differences.

These results do not independently establish that the quantized outputs are incorrect or semantically inferior.

A future evaluation should use semantic and task-specific quality measurements.

## 6. Engineering analysis

### FP16

FP16 provides the best throughput and lowest measured latency in these experiments.

It is the strongest choice when inference performance is the primary objective and the available GPU memory is sufficient.

### INT8

INT8 reduced model allocation, but its performance was unexpectedly poor on the tested Tesla T4 setup.

The result highlights the importance of evaluating actual quantization kernels and hardware rather than assuming lower precision guarantees faster inference.

### INT4

INT4 provided the best memory-performance compromise among the tested quantized configurations.

It substantially reduced model allocation while maintaining considerably higher throughput than INT8.

However, FP16 remained faster.

## 7. Experimental limitations

1. GPU memory measurements were collected under different pre-existing allocation conditions. Incremental model allocation is reported, but the experiments were not fully isolated memory comparisons.
2. The INT8 experiment had approximately 1.682 GB allocated before model loading, while the FP16 baseline began from a clean allocation state.
3. The experiments used one GPU model and one LLM. Results should not be generalized to every GPU architecture or model.
4. Token-position agreement does not measure semantic quality.
5. The reported average P95 is an average of workload-level P95 measurements, not a pooled P95 across all individual runs.
6. The experiments measure Hugging Face and bitsandbytes inference behaviour, not a custom low-level quantization kernel.
7. No claim is made that INT4 or INT8 universally improves inference speed.

## 8. Artifacts

```text
results/phase6/
├── fp16_baseline/
│   ├── fp16_benchmark_results.csv
│   ├── fp16_benchmark_summary.json
│   └── README.md
│
├── int8_quantization/
│   ├── int8_benchmark_results.csv
│   ├── int8_benchmark_summary.json
│   ├── int8_fp16_quality_comparison.csv
│   ├── int8_fp16_quality_comparison.json
│   └── README.md
│
├── int4_quantization/
│   ├── int4_benchmark_results.csv
│   ├── int4_benchmark_summary.json
│   ├── int4_fp16_quality_comparison.csv
│   ├── int4_fp16_quality_comparison.json
│   └── README.md
│
└── precision_comparison/
    ├── precision_comparison.csv
    ├── precision_aggregate_comparison.csv
    └── precision_comparison.json
```

## 9. Conclusion

Phase 6 demonstrates the practical trade-offs involved in LLM weight quantization.

FP16 delivered the highest inference throughput, INT4 delivered the lowest measured incremental model allocation, and INT8 performed worst in throughput on the tested Tesla T4.

The findings reinforce that quantization must be evaluated across memory consumption, latency, throughput, and output quality rather than bit width alone.

**Phase 6 completed: FP16 baseline, INT8 quantization, INT4 NF4 quantization, and unified precision benchmarking.**