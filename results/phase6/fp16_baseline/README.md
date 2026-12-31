# Phase 6.1 — FP16 Inference Baseline

## Overview

This experiment establishes the FP16 reference baseline for Phase 6 of the LLM Inference Optimization Engine.

The objective is to measure the inference performance and GPU memory consumption of Qwen2.5-1.5B-Instruct using standard FP16 model weights on an NVIDIA Tesla T4.

The results provide a reference for evaluating INT8 and INT4 weight quantization.

## Experimental Environment

| Component | Configuration |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| GPU | NVIDIA Tesla T4 |
| GPU memory | 16 GB class |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| CUDA | 13.0 |
| Precision | FP16 |
| Device | cuda:0 |
| Generation | Greedy decoding |
| Maximum generated tokens | 100 |
| Warmup runs | 1 per workload |
| Measured runs | 5 per workload |

## Model Loading

The model was loaded in FP16:

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
).to(DEVICE)
```

The model was configured in evaluation mode.

### Model Validation

| Metric | Result |
|---|---:|
| Total parameters | 1,543,714,304 |
| Parameter dtype | FP16 |
| Model training mode | False |
| Device | cuda:0 |
| Validation | Passed |

## Model Loading and Memory Measurements

| Metric | Result |
|---|---:|
| Tokenizer loading time | 1.641 s |
| Model loading time | 24.968 s |
| GPU allocation before loading | 0.000 GiB |
| GPU allocation after loading | 2.876 GiB |
| Incremental model allocation | 2.876 GiB |
| GPU reserved after loading | 3.061 GiB |
| Peak GPU allocation during loading | 2.876 GiB |

The measured allocation is consistent with the approximate storage requirement of 1.544 billion FP16 parameters.

At two bytes per parameter, the theoretical parameter storage is approximately 2.876 GiB.

Actual GPU allocation can also include implementation-dependent model buffers and other tensors.

## Benchmark Methodology

Three fixed workloads were evaluated:

1. `kv_cache`
2. `continuous_batching`
3. `inference_architecture`

Each workload used:

- One warmup run.
- Five measured runs.
- Greedy decoding.
- Maximum generation length of 100 tokens.
- GPU synchronization around timing measurements.

The following metrics were collected:

- End-to-end latency.
- Time to first token (TTFT).
- Median inter-token latency (ITL).
- P95 inter-token latency.
- Output tokens per second.
- Peak GPU allocation.
- Incremental peak GPU allocation.

TTFT and ITL measurements use a generation streamer and therefore include instrumentation overhead. These measurements are diagnostic and should not be interpreted as completely uninstrumented serving latency.

## Benchmark Results

### Aggregate Results

| Workload | Median latency | P95 latency | Median throughput |
|---|---:|---:|---:|
| KV cache | 3.486 s | 3.527 s | 28.684 tok/s |
| Continuous batching | 3.550 s | 3.587 s | 28.168 tok/s |
| Inference architecture | 3.505 s | 3.531 s | 28.531 tok/s |

### TTFT and ITL

| Workload | Median TTFT | Median ITL |
|---|---:|---:|
| KV cache | 41.01 ms | 34.48 ms |
| Continuous batching | 42.23 ms | 35.26 ms |
| Inference architecture | 41.31 ms | 34.69 ms |

### Peak GPU Memory

| Workload | Peak GPU allocation | Incremental peak allocation |
|---|---:|---:|
| KV cache | 2.892 GiB | 6.62 MiB |
| Continuous batching | 2.892 GiB | 6.48 MiB |
| Inference architecture | 2.892 GiB | 6.66 MiB |

## Output Consistency

All three workloads successfully completed five measured runs.

| Validation | Result |
|---|---|
| KV cache workload | Passed |
| Continuous batching workload | Passed |
| Inference architecture workload | Passed |
| Generated tokens per measured run | 100 |
| Total measured runs | 15 |
| Output repeatability | Passed |

Output repeatability means repeated greedy-generation runs produced identical token sequences for each workload.

This is an internal consistency check, not a comparison against another inference implementation.

## Observations

1. FP16 model allocation was approximately 2.876 GiB.
2. Median throughput remained between 28.17 and 28.68 tokens per second across workloads.
3. Median TTFT remained approximately 41–42 ms.
4. The benchmark showed relatively consistent latency across the three prompts.
5. Generation required approximately 6.5 MiB of additional peak GPU allocation above the loaded model in these experiments.

## Limitations

- Results are specific to Qwen2.5-1.5B-Instruct and Tesla T4.
- Five measured repetitions provide preliminary rather than extensive statistical evidence.
- Instrumented TTFT and ITL include timing overhead.
- The experiment evaluates single-request generation rather than concurrent serving.
- These measurements do not establish performance against a production inference server.

## Conclusion

The FP16 experiment establishes a reproducible reference baseline for evaluating quantization.

The model uses approximately 2.876 GiB of incremental GPU allocation and achieves approximately 28–29 generated tokens per second under the tested single-request workloads.

These measurements will serve as the reference for INT8 and INT4 experiments in Phase 6.

## Artifacts

| File | Description |
|---|---|
| `fp16_benchmark_results.csv` | Raw measurements from all 15 benchmark runs |
| `fp16_benchmark_summary.json` | Aggregated metrics and experiment metadata |

## Status

- [x] FP16 environment validation
- [x] Model loading and dtype validation
- [x] Generation smoke test
- [x] Three-workload benchmark
- [x] TTFT and ITL measurements
- [x] GPU memory measurements
- [x] Output repeatability validation
- [x] CSV and JSON artifacts saved
- [x] Experiment documented