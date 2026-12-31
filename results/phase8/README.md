# Phase 8 — CUDA/Triton Kernel Integration

## 1. Objective

Phase 8 integrates the custom CUDA/Triton kernels developed in Phase 7 into the Hugging Face Qwen2.5-1.5B-Instruct model.

The objective was to determine whether custom GPU kernels could improve end-to-end autoregressive generation performance while preserving generated-token agreement with the original PyTorch implementations.

Two kernels were integrated:

- **RMSNorm:** replaces the original Qwen2 RMSNorm operations with a custom Triton implementation.
- **RoPE:** replaces the original rotary positional embedding computation with a custom Triton implementation.

The custom attention kernel from Phase 7 was not integrated because its performance was substantially worse than PyTorch SDPA in the tested configurations.

## 2. Experimental environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA Tesla T4 |
| GPU memory | 14.562 GB |
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| Precision | FP16 |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| Triton | 3.6.0 |
| Transformers | 5.20.2 |
| CUDA | 13.0 |

All integration experiments used the same model and GPU.

## 3. RMSNorm integration

### Implementation

The Phase 7 Triton RMSNorm kernel was integrated into the Qwen2 model through a custom `TritonQwen2RMSNorm` module.

The wrapper preserves the original module's weight and epsilon configuration and delegates the normalization calculation to the Triton kernel.

The integration replaced all **57 Qwen2 RMSNorm modules**:

- 28 input layer normalization modules.
- 28 post-attention layer normalization modules.
- 1 final model normalization module.

### Numerical correctness

Every one of the 57 modules passed the numerical comparison against its original PyTorch implementation.

The validation used random FP16 inputs with `rtol=2e-2` and `atol=2e-2`.

The maximum absolute error recorded across the module-level results was approximately 0.0078125.

Full-model logits were not numerically identical, but generated-token agreement was maintained in the tested generation comparison.

### End-to-end benchmark

| Workload | PyTorch median | Triton median | Latency reduction | Throughput improvement |
|---|---:|---:|---:|---:|
| KV cache | 3.4792 s | 3.2427 s | 6.80% | 7.29% |
| Continuous batching | 3.5075 s | 3.2279 s | 7.97% | 8.66% |
| Inference architecture | 3.4680 s | 3.2062 s | 7.55% | 8.16% |

All three workload comparisons passed generated-token agreement.

## 4. RoPE integration

### Implementation

The Phase 7 Triton RoPE kernel was integrated into Qwen2's rotary positional embedding path.

Qwen2 attention represents query and key tensors as:

`[batch, heads, sequence_length, head_dim]`

The Triton implementation expects:

`[batch, sequence_length, heads, head_dim]`

The integration wrapper therefore performs the necessary transpose and contiguous conversion, invokes the Triton kernel for query and key tensors, and converts the results back to the original layout.

This layout conversion is part of the integrated implementation and is included in the end-to-end generation benchmark.

### Numerical correctness

The integrated Triton implementation was compared against the original Qwen2 rotary positional embedding calculation using the model's actual cosine and sine tensors.

The observed maximum absolute errors were:

- Query: approximately 0.001953125.
- Key: approximately 0.001953125.

Both passed the numerical comparison.

The full-model comparison showed small logit differences, but generated-token agreement was maintained in the tested generation run.

### End-to-end benchmark

| Workload | PyTorch median | Triton median | Latency reduction | Throughput improvement |
|---|---:|---:|---:|---:|
| KV cache | 3.4360 s | 3.3936 s | 1.23% | 1.25% |
| Continuous batching | 3.4650 s | 3.4415 s | 0.68% | 0.68% |
| Inference architecture | 3.4508 s | 3.3643 s | 2.51% | 2.57% |

All three workload comparisons passed generated-token agreement.

## 5. Combined RMSNorm and RoPE integration

Both Triton kernels were enabled simultaneously.

The original PyTorch RMSNorm and RoPE implementations were compared against the integrated Triton implementations.

### Benchmark results

| Workload | PyTorch median | Combined Triton median | Latency reduction | Throughput improvement |
|---|---:|---:|---:|---:|
| KV cache | 3.4789 s | 3.0880 s | 11.24% | 12.66% |
| Continuous batching | 3.4710 s | 3.1012 s | 10.65% | 11.92% |
| Inference architecture | 3.4515 s | 3.0935 s | 10.37% | 11.57% |

Generated-token agreement passed for all three workloads.

The combined integration demonstrated a larger improvement than either individual integration in these experiments.

## 6. Alternating-order paired benchmark

To reduce potential measurement-order bias, an additional paired benchmark was conducted.

For every workload:

1. Both implementations received warmup runs.
2. Five measured pairs were executed.
3. The implementation order alternated between PyTorch → Triton and Triton → PyTorch.
4. Each pair recorded both generation latencies and generated-token agreement.
5. The original model implementations were restored after the benchmark.

This produced 15 paired measurements across three workloads.

### Paired benchmark results

| Workload | PyTorch median | Triton median | Median paired improvement | Mean paired improvement |
|---|---:|---:|---:|---:|
| KV cache | 3.4303 s | 3.0811 s | 10.34% | 10.63% |
| Continuous batching | 3.4394 s | 3.0665 s | 10.63% | 10.74% |
| Inference architecture | 3.4060 s | 3.0890 s | 10.42% | 10.20% |

**Overall median paired latency improvement: 10.57%.**

Correctness results:

- Measured pairs: 15.
- Token-agreement successes: 15.
- Token-agreement failures: 0.
- Original RMSNorm modules restored: 57.
- Original RoPE implementation restored: Yes.

The alternating-order results provide the primary evidence for the combined integration's performance improvement.

## 7. Key findings

### RMSNorm

The custom RMSNorm implementation produced consistent end-to-end latency reductions across all three workloads.

### RoPE

The custom RoPE implementation produced smaller but positive end-to-end improvements in all three workloads.

The Qwen2 tensor-layout conversion is part of the integrated implementation and should be considered when interpreting these results.

### Combined integration

Enabling both Triton kernels together produced a consistent performance improvement across all tested workloads.

The alternating-order paired benchmark reported a 10.57% overall median paired latency improvement.

### Attention

The custom attention implementation from Phase 7 was not included in the integrated model because the tested Triton attention configurations performed worse than PyTorch SDPA.

The integrated model therefore retains the existing PyTorch attention implementation.

## 8. Limitations

The results should be interpreted within the following experimental boundaries:

1. Measurements were performed on one NVIDIA Tesla T4 GPU.
2. The model tested was Qwen2.5-1.5B-Instruct in FP16.
3. The paired benchmark contains five measured pairs per workload.
4. Results may differ across GPU architectures, model sizes, sequence lengths, and batch sizes.
5. Generated-token agreement does not establish bitwise-identical logits or universal semantic equivalence.
6. Full-model numerical comparisons showed small differences between the original and integrated implementations.
7. The reported generation latency is end-to-end latency for the benchmarked generation operation, not a separate TTFT or ITL measurement.
8. The results do not establish improvements in multi-request serving throughput under a production serving workload.
9. These experiments do not demonstrate that the integrated kernels outperform every native or compiler-optimized implementation on other hardware.

Further evaluation should include more repetitions, additional model architectures, varied prompt and generation lengths, and more GPU architectures.

## 9. Artifacts

The Phase 8 results directory contains:

```text
phase8/
├── environment_metadata.json
├── rmsnorm_module_correctness.csv
├── rmsnorm_integration/
│   ├── pytorch_rmsnorm_benchmark.csv
│   ├── triton_rmsnorm_benchmark.csv
│   └── rmsnorm_comparison.csv
├── rope_integration/
│   ├── pytorch_rope_benchmark.csv
│   ├── triton_rope_benchmark.csv
│   └── rope_comparison.csv
├── combined_kernel_integration/
│   ├── pytorch_combined_benchmark.csv
│   ├── triton_combined_benchmark.csv
│   └── combined_comparison.csv
└── paired_kernel_integration/
    ├── paired_kernel_benchmark.csv
    └── paired_kernel_summary.csv
```

These CSV files preserve the recorded measurements and correctness results for further analysis.

## 10. Conclusion

Phase 8 successfully integrated the custom Triton RMSNorm and RoPE kernels into Qwen2.5-1.5B-Instruct.

Both kernels passed their module/operator-level numerical validation, and generated-token agreement was maintained in the tested end-to-end comparisons.

The combined implementation demonstrated consistent improvements across all three benchmark workloads.

The alternating-order paired benchmark measured an overall median paired latency improvement of **10.57%**, with all 15 paired token comparisons passing.

Phase 8 establishes that carefully integrated custom GPU kernels can improve end-to-end inference performance in the tested configuration, while also demonstrating the importance of numerical validation, integration overhead, and controlled benchmarking.

**Status: Phase 8 experiments and result collection completed.**