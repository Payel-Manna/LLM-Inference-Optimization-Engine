# INT4 NF4 Weight Quantization — Phase 6.3

## Overview

This experiment evaluates 4-bit weight quantization using bitsandbytes NF4 on the Qwen2.5-1.5B-Instruct model.

The objective is to measure the impact of INT4 quantization on:

- GPU memory consumption
- Time to First Token (TTFT)
- Inter-Token Latency (ITL)
- End-to-end inference latency
- Output token throughput
- Output consistency compared with FP16

The experiment uses an NVIDIA Tesla T4 GPU and FP16 computation with NF4-quantized model weights.

## 1. Experimental Configuration

| Parameter | Value |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| GPU | NVIDIA Tesla T4 |
| Quantization library | bitsandbytes |
| Quantization method | NF4 |
| Weight precision | 4-bit |
| Compute dtype | FP16 |
| Double quantization | Enabled |
| Device | CUDA:0 |
| Maximum generated tokens | 100 |
| Warmup runs | 1 |
| Measured runs | 5 per workload |
| Workloads | 3 |
| Total measured runs | 15 |
| Generation strategy | Greedy decoding |

### Quantization configuration

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
```

NF4 is a 4-bit data representation designed for normally distributed model weights.

Double quantization reduces the memory overhead associated with quantization constants.

## 2. Model Loading and Memory Measurements

| Metric | Result |
|---|---:|
| Tokenizer load time | 0.704 seconds |
| Model load time | 2.269 seconds |
| GPU allocated before model loading | 2.117 GB |
| GPU allocated after model loading | 3.197 GB |
| Incremental GPU allocation | 1.080 GB |
| GPU reserved after model loading | 3.338 GB |
| Peak GPU allocation during loading | 3.221 GB |

The incremental GPU allocation was approximately 1.080 GB.

**Memory measurement limitation:** The GPU already had approximately 2.117 GB allocated before the model was loaded. Therefore, the incremental allocation is reported separately and should not be interpreted as an isolated measurement of total GPU memory consumption.

## 3. Quantization Validation

The loaded model was inspected to verify that bitsandbytes actually replaced its linear layers with 4-bit quantized modules.

| Validation | Result |
|---|---:|
| Model class | Qwen2ForCausalLM |
| Training mode | False |
| Reported parameter count | 888,616,448 |
| bitsandbytes Linear4bit layers | 196 |
| bitsandbytes Linear8bitLt layers | 0 |
| Remaining ordinary PyTorch Linear layers | 1 |
| Model device | CUDA:0 |

The model passed validation with 196 Linear4bit modules and no Linear8bitLt modules.

The reported parameter count reflects the quantized model's exposed parameter representation and should not be interpreted as a reduction in the original model's logical parameter count.

## 4. Smoke Test

A 16-token greedy generation smoke test was performed before benchmarking.

| Metric | Result |
|---|---:|
| Prompt tokens | 13 |
| Generated tokens | 16 |
| Generation latency | 0.844 seconds |
| Status | Passed |

The model successfully generated output using the INT4 configuration.

## 5. Benchmark Results

Three workloads were evaluated:

1. `kv_cache`
2. `continuous_batching`
3. `inference_architecture`

Each workload used one warmup run followed by five measured runs.

All 15 measured runs generated exactly 100 tokens.

### Aggregate results

| Metric | KV Cache | Continuous Batching | Inference Architecture |
|---|---:|---:|---:|
| Median latency | 4.943 s | 4.859 s | 4.897 s |
| P95 latency | 5.008 s | 4.885 s | 4.936 s |
| Median throughput | 20.23 tok/s | 20.58 tok/s | 20.42 tok/s |
| Median TTFT | 56.71 ms | 57.49 ms | 56.24 ms |
| Median of run-level median ITL | 49.13 ms | 48.06 ms | 48.48 ms |
| Maximum peak GPU allocation | 2.769 GB | 2.768 GB | 2.769 GB |

### Overall observations

Across the three workloads:

- Average workload median latency: **4.8995 seconds**
- Average workload median P95 latency: **4.9432 seconds**
- Average workload median throughput: **20.4113 tokens/second**
- Average workload median TTFT: **56.81 ms**

The results were relatively consistent across the three workloads.

## 6. Output Repeatability

All measured runs used deterministic greedy decoding.

| Workload | Repeatability |
|---|---|
| KV cache | Passed |
| Continuous batching | Passed |
| Inference architecture | Passed |

All five measured runs for each workload produced identical token sequences within that workload.

This confirms repeatability under the tested configuration.

## 7. FP16 Output Comparison

The INT4 outputs were compared with an FP16 reference model using the same prompts and greedy decoding configuration.

### Token-position agreement

| Workload | Matching Positions | Agreement | Exact Match |
|---|---:|---:|---|
| KV cache | 4 / 100 | 4% | False |
| Continuous batching | 8 / 100 | 8% | False |
| Inference architecture | 2 / 100 | 2% | False |

None of the three INT4 outputs matched the FP16 reference token-for-token.

### Interpretation

Quantization changes model weight representations and can alter output-token probabilities.

In autoregressive generation, an early token difference can change the context used for subsequent predictions, resulting in substantial sequence divergence.

Token-position agreement is therefore a useful diagnostic, but it is not a complete semantic-quality measurement.

These results establish output divergence from FP16; they do not independently establish that the generated answers are semantically incorrect.

A future evaluation should include semantic similarity, task-specific correctness, and potentially human or model-based assessment.

## 8. Comparison with FP16 and INT8

The unified Phase 6 comparison produced the following aggregate results:

| Metric | FP16 | INT8 | INT4 |
|---|---:|---:|---:|
| Incremental model allocation | 2.8762 GB | 1.6650 GB | 1.0795 GB |
| Average median latency | 3.5138 s | 14.4749 s | 4.8995 s |
| Average median throughput | 28.4612 tok/s | 6.9088 tok/s | 20.4113 tok/s |
| Average median TTFT | 41.5 ms | 179.7 ms | 56.8 ms |

### Key findings

- INT4 reduced incremental model allocation by approximately 62.5% compared with FP16.
- INT4 reduced incremental model allocation by approximately 35.2% compared with INT8.
- INT4 achieved approximately 2.95 times the throughput of INT8.
- INT4 throughput was approximately 28.3% lower than FP16.

INT4 provided a better memory-performance balance than INT8 in this particular experiment, but FP16 remained the fastest configuration.

These findings are specific to the tested model, Tesla T4 GPU, software stack, and inference configuration.

## 9. Experimental Limitations

1. The GPU had pre-existing allocations before INT4 model loading.
2. Memory allocation comparisons across precision configurations were not performed under identical clean-session conditions.
3. Only one model and one GPU architecture were evaluated.
4. Token agreement does not fully measure semantic quality.
5. The experiment uses bitsandbytes quantization rather than a custom INT4 quantization implementation.
6. No universal inference speedup is claimed from using INT4.
7. The experiment evaluates single-request generation rather than concurrent INT4 serving.

## 10. Generated Artifacts

```text
results/phase6/int4_quantization/
├── int4_benchmark_results.csv
├── int4_benchmark_summary.json
├── int4_fp16_quality_comparison.csv
├── int4_fp16_quality_comparison.json
└── README.md
```

- `int4_benchmark_results.csv`: Individual measured benchmark runs.
- `int4_benchmark_summary.json`: Aggregate metrics and experiment metadata.
- `int4_fp16_quality_comparison.csv`: Token-position agreement results.
- `int4_fp16_quality_comparison.json`: Structured output comparison results.
- `README.md`: Experiment methodology, findings, and limitations.

## 11. Conclusion

The INT4 NF4 experiment successfully demonstrated 4-bit weight quantization using bitsandbytes on an NVIDIA Tesla T4.

It achieved approximately 1.080 GB of incremental model allocation and 20.41 tokens/second average workload median throughput.

Compared with FP16, INT4 substantially reduced model allocation but introduced additional inference latency. Compared with INT8, INT4 delivered considerably better throughput in this environment.

The experiment demonstrates that precision selection involves trade-offs between memory consumption, inference performance, and output consistency.

**Phase 6.3 completed: INT4 NF4 quantization, model validation, benchmarking, repeatability testing, and FP16 output comparison.**