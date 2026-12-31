# Phase 7 — CUDA and Triton Kernel Optimization

## Overview

Phase 7 explores GPU kernel optimization using **CUDA, Triton and PyTorch** as part of the LLM Inference Optimization Engine.

The objective was to implement and benchmark custom GPU kernels for three operations commonly used in transformer inference:

1. RMSNorm — Root Mean Square Layer Normalization.
2. RoPE — Rotary Positional Embeddings.
3. Causal GQA Attention — Causal Grouped-Query Attention.

The experiments focused on:

- Understanding GPU kernel execution and Triton programming.
- Implementing custom GPU kernels.
- Validating numerical correctness against PyTorch references.
- Comparing custom kernels with native PyTorch implementations.
- Experimenting with launch configurations and tiling.
- Measuring GPU execution latency using CUDA events and CUDA Graph replay.
- Identifying performance bottlenecks and hardware limitations.

**Important:** These are standalone operator experiments. Their measured speedups do not establish equivalent improvements in complete model inference.

---

## 1. Experimental Environment

All experiments were conducted using Kaggle GPU acceleration.

| Component | Configuration |
|---|---|
| GPU | NVIDIA Tesla T4 |
| GPU memory | Approximately 14.56 GB |
| GPU compute capability | 7.5 |
| Device | `cuda:0` |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |
| Triton | 3.6.0 |
| Precision | FP16 |
| Model reference | Qwen/Qwen2.5-1.5B-Instruct |

The RoPE and attention experiments use Qwen2.5 attention dimensions.

### Benchmark methodology

The experiments use GPU-side timing rather than relying exclusively on ordinary Python wall-clock timing.

Two measurement approaches were used:

**CUDA event benchmarking**

- Warmup runs before measurement.
- GPU synchronization around measured execution.
- Individual latency measurements in milliseconds.
- Median and P95 latency reporting.

**CUDA Graph benchmarking**

- CUDA Graph capture and replay.
- Repeated graph execution to reduce Python launch overhead.
- Median and P95 latency measurements across measured rounds.

The initial RMSNorm comparison uses a different benchmarking configuration from the later CUDA Graph experiment. These results are reported separately and should not be compared as though they were obtained under identical measurement conditions.

For speedup calculations:

\[
\text{Speedup} =
\frac{\text{Reference latency}}
{\text{Custom kernel latency}}
\]

A value greater than 1 means the custom implementation is faster.

---

# 2. RMSNorm Optimization

## 2.1 Objective

RMSNorm is a normalization operation used in transformer architectures.

For input \(x\), learnable weight \(w\), and numerical stability constant \(\epsilon\):

\[
\operatorname{RMSNorm}(x)=
\frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}
\odot w
\]

The goal was to implement this operation using Triton and compare it against PyTorch implementations.

## 2.2 Implementation

Two implementations were evaluated:

**PyTorch reference**

The reference computes the mean squared value, applies reciprocal square root normalization and multiplies by the weight.

**Custom Triton RMSNorm**

The Triton implementation:

1. Assigns a GPU program to each input row.
2. Loads input elements and normalization weights.
3. Accumulates squared values in FP32.
4. Computes the mean squared value.
5. Applies reciprocal square root normalization.
6. Multiplies by the weight.
7. Stores the output in the original input dtype.

The custom kernel uses FP32 intermediate calculations and FP16 input/output tensors.

The kernel was tested with:

- Hidden dimensions of 512, 1024, 2048 and 4096.
- Batch sizes from 1 to 256.

## 2.3 Correctness validation

The custom implementation passed correctness tests across all six benchmark shapes.

| Batch size | Hidden size | Maximum absolute error | Result |
|---:|---:|---:|---|
| 1 | 512 | 0.000000 | PASS |
| 8 | 1024 | 0.000244 | PASS |
| 32 | 2048 | 0.001953 | PASS |
| 64 | 4096 | 0.000244 | PASS |
| 128 | 4096 | 0.000488 | PASS |
| 256 | 4096 | 0.001953 | PASS |

The custom Triton implementation also passed direct correctness comparisons against native `torch.nn.functional.rms_norm`.

## 2.4 Initial PyTorch versus Triton benchmark

The initial experiment compared the custom Triton implementation against an eager PyTorch reference.

| Batch | Hidden size | Eager PyTorch (ms) | Triton (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 512 | 0.147760 | 0.051168 | 2.89x |
| 8 | 1024 | 0.143696 | 0.048784 | 2.95x |
| 32 | 2048 | 0.140032 | 0.048512 | 2.89x |
| 64 | 4096 | 0.148464 | 0.053248 | 2.79x |
| 128 | 4096 | 0.148896 | 0.053248 | 2.80x |
| 256 | 4096 | 0.249840 | 0.050416 | 4.96x |

The initial results suggested that the fused Triton implementation was faster than the unfused eager PyTorch reference.

However, this comparison does not establish that Triton is faster than PyTorch's optimized native RMSNorm implementation.

## 2.5 Three-way comparison against native PyTorch

A more meaningful comparison was performed between:

1. Unfused eager PyTorch reference.
2. Native `torch.nn.functional.rms_norm`.
3. Custom Triton RMSNorm.

All three implementations were measured using the same benchmark helper for each shape.

| Batch | Hidden | Eager PyTorch (ms) | Native PyTorch (ms) | Triton (ms) |
|---:|---:|---:|---:|---:|
| 1 | 512 | 0.190256 | 0.029088 | 0.048016 |
| 8 | 1024 | 0.137520 | 0.032768 | 0.052304 |
| 32 | 2048 | 0.142800 | 0.032768 | 0.053312 |
| 64 | 4096 | 0.140080 | 0.030080 | 0.048400 |
| 128 | 4096 | 0.141632 | 0.032512 | 0.050832 |
| 256 | 4096 | 0.248064 | 0.036512 | 0.052736 |

### Findings

The Triton implementation was consistently faster than the unfused eager reference but slower than native PyTorch RMSNorm in this benchmark.

The Triton/native PyTorch speed ratios were approximately:

| Batch | Hidden | Triton/native speed ratio |
|---:|---:|---:|
| 1 | 512 | 0.606x |
| 8 | 1024 | 0.626x |
| 32 | 2048 | 0.615x |
| 64 | 4096 | 0.621x |
| 128 | 4096 | 0.640x |
| 256 | 4096 | 0.692x |

This demonstrates why comparing a fused custom kernel only against an unfused reference can produce misleading optimization claims.

## 2.6 Warp configuration tuning

The kernel was tested with:

\[
\text{num\_warps} \in \{1,2,4,8\}
\]

The six workload shapes were tested with each configuration.

Best observed configurations:

| Batch | Hidden size | Best warps | Triton median (ms) |
|---:|---:|---:|---:|
| 1 | 512 | 4 | 0.047712 |
| 8 | 1024 | 2 | 0.048720 |
| 32 | 2048 | 1 | 0.048288 |
| 64 | 4096 | 1 | 0.047872 |
| 128 | 4096 | 2 | 0.047952 |
| 256 | 4096 | 1 | 0.049504 |

The best launch configuration varied with the workload.

The tuning improved the custom kernel's launch configuration, but did not make it faster than native PyTorch in the ordinary benchmark.

## 2.7 CUDA Graph RMSNorm comparison

A separate experiment compared native PyTorch RMSNorm and the custom Triton implementation using CUDA Graph replay.

| Batch | Hidden | Native PyTorch (ms) | Triton (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 512 | 0.004860 | 0.004013 | 1.21x |
| 8 | 1024 | 0.005945 | 0.004488 | 1.32x |
| 32 | 2048 | 0.008356 | 0.005905 | 1.42x |
| 64 | 4096 | 0.012996 | 0.008145 | 1.60x |
| 128 | 4096 | 0.012839 | 0.009603 | 1.34x |
| 256 | 4096 | 0.019351 | 0.013745 | 1.41x |

The Triton implementation was faster in all six CUDA Graph workloads.

The arithmetic mean of the six speedup ratios was approximately **1.38x**.

### RMSNorm conclusion

The experiment successfully demonstrated:

- Custom Triton kernel implementation.
- Numerical correctness across multiple shapes.
- FP32 intermediate accumulation.
- Warp configuration tuning.
- Different performance outcomes under eager and CUDA Graph execution.

The CUDA Graph experiment showed a consistent advantage for the custom kernel under its tested conditions.

These results are operator-level measurements and do not establish an end-to-end model inference speedup.

---

# 3. Rotary Positional Embeddings (RoPE)

## 3.1 Objective

RoPE introduces positional information into transformer attention by rotating query and key vectors according to their token positions.

The experiment implemented a custom Triton RoPE kernel and validated it against both a PyTorch reference and the actual Qwen2.5 implementation.

## 3.2 Mathematical operation

For a query or key vector split into two halves:

\[
x=[x_1,x_2]
\]

The rotation operation is:

\[
\operatorname{RoPE}(x)=
\begin{bmatrix}
x_1\cos(\theta)-x_2\sin(\theta)\\
x_2\cos(\theta)+x_1\sin(\theta)
\end{bmatrix}
\]

The implementation uses the half-split rotation convention used by Qwen2.5.

## 3.3 Triton implementation

The custom kernel processes the input tensor and applies the rotation using cosine and sine values.

The implementation supports:

- Query and key tensors.
- Multiple attention heads.
- Multiple batch sizes.
- Different sequence lengths.
- FP16 input and output tensors.

The kernel was first tested independently and subsequently validated using actual Qwen2.5 rotary embedding outputs.

## 3.4 Qwen2.5 compatibility

The model used for validation:

`Qwen/Qwen2.5-1.5B-Instruct`

Relevant configuration:

| Parameter | Value |
|---|---:|
| RoPE type | default |
| RoPE theta | 1,000,000 |
| Attention heads | 12 |
| Head dimension | 128 |
| Precision | FP16 |

The actual cosine and sine values were obtained from Qwen2.5's rotary embedding implementation.

The custom Triton implementation was compared against Hugging Face's `apply_rotary_pos_emb`.

### Correctness results

| Tensor | Maximum absolute error | Result |
|---|---:|---|
| Query | 0.00390625 | PASS |
| Key | 0.00390625 | PASS |

Both query and key outputs passed numerical comparison using:

- Relative tolerance: 0.02
- Absolute tolerance: 0.02

This verified compatibility with the tested Qwen2.5 RoPE implementation.

## 3.5 CUDA Graph benchmark

The actual Qwen2.5 RoPE implementation was benchmarked against the PyTorch reference.

Each workload uses 12 attention heads and head dimension 128.

| Batch | Sequence | PyTorch median (ms) | Triton median (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 16 | 0.054033 | 0.006512 | 8.30x |
| 1 | 64 | 0.050114 | 0.009098 | 5.51x |
| 1 | 128 | 0.039805 | 0.007665 | 5.19x |
| 1 | 512 | 0.155279 | 0.040223 | 3.86x |
| 2 | 512 | 0.358133 | 0.086833 | 4.12x |

The arithmetic mean of the five speedup ratios was approximately **5.40x**.

The Triton implementation was faster in all five tested workloads.

### RoPE findings

- The custom implementation matched Qwen2.5's rotary embedding behavior within the tested tolerances.
- Query and key outputs both passed correctness validation.
- Triton achieved lower measured latency across all five CUDA Graph workloads.
- Speedup varied with batch size and sequence length.

### RoPE conclusion

The experiment demonstrated that a custom Triton RoPE kernel can reproduce the tested Qwen2.5 positional rotation behavior and achieve substantial standalone operator latency improvements under CUDA Graph replay.

This is not evidence of an equivalent improvement in complete model inference.

---

# 4. Causal Grouped-Query Attention

## 4.1 Objective

The attention experiment implemented a custom causal grouped-query attention kernel using Triton.

The implementation uses:

- 12 query heads.
- 2 key/value heads.
- Head dimension 128.
- FP16 tensors.
- Causal attention masking.
- Tiled computation.
- Online softmax.

This configuration reflects the attention dimensions used by Qwen2.5-1.5B.

## 4.2 Grouped-Query Attention

In grouped-query attention, multiple query heads share a key/value head.

For this configuration:

\[
\text{Group size} =
\frac{12}{2}=6
\]

Each key/value head is shared by six query heads.

The custom implementation maps each query head to its corresponding key/value head.

The PyTorch reference expands the key/value heads using `repeat_interleave` before calling:

`torch.nn.functional.scaled_dot_product_attention`

with causal masking enabled.

This reference can use highly optimized PyTorch attention backends.

## 4.3 Triton attention implementation

The kernel implements tiled causal attention.

The major steps are:

1. Load a query tile.
2. Identify the corresponding key/value head.
3. Load key and value tiles.
4. Compute scaled query-key scores.
5. Apply causal masking.
6. Maintain online softmax statistics.
7. Accumulate weighted values.
8. Normalize and store the output.

The kernel uses online softmax to avoid materializing the complete attention score matrix.

The original implementation processed unnecessary future key blocks. The causal loop was subsequently modified so that each query block processes only key blocks up to its own position.

This reduced unnecessary computation while preserving causal correctness.

## 4.4 Correctness validation

The implementation was tested across five workloads.

| Batch | Sequence length | Query heads | KV heads | Head dimension | Maximum absolute error | Result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 16 | 12 | 2 | 128 | 0.000122 | PASS |
| 1 | 64 | 12 | 2 | 128 | 0.000488 | PASS |
| 1 | 128 | 12 | 2 | 128 | 0.000977 | PASS |
| 1 | 512 | 12 | 2 | 128 | 0.000977 | PASS |
| 2 | 512 | 12 | 2 | 128 | 0.000977 | PASS |

All five workloads passed numerical comparison against the PyTorch SDPA reference.

The maximum observed absolute error was approximately 0.000977.

## 4.5 Initial CUDA Graph benchmark

The optimized causal-loop version was benchmarked against PyTorch SDPA.

| Batch | Sequence | PyTorch median (ms) | Triton median (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 16 | 0.044157 | 0.113277 | 0.390x |
| 1 | 64 | 0.020664 | 0.132557 | 0.156x |
| 1 | 128 | 0.030451 | 0.460189 | 0.066x |
| 1 | 512 | 0.168786 | 5.184716 | 0.033x |
| 2 | 512 | 0.357886 | 10.297469 | 0.035x |

The custom implementation was slower than PyTorch SDPA across all five workloads.

Although the causal-loop modification reduced unnecessary work, it did not make the kernel competitive with the PyTorch reference.

## 4.6 Tile configuration tuning

Six tile configurations were evaluated:

| Configuration | BLOCK_M | BLOCK_N | num_warps |
|---|---:|---:|---:|
| 1 | 32 | 64 | 4 |
| 2 | 32 | 128 | 4 |
| 3 | 64 | 64 | 4 |
| 4 | 64 | 128 | 4 |
| 5 | 64 | 64 | 8 |
| 6 | 128 | 64 | 8 |

Three workloads were used:

- Batch 1, sequence 128.
- Batch 1, sequence 512.
- Batch 2, sequence 512.

This produced 18 configuration-workload combinations.

### Tuning outcomes

- Nine combinations completed benchmarking and passed correctness.
- Nine combinations failed due to shared-memory resource limitations during compilation.
- The original configuration remained the fastest among successful configurations.

The configurations using larger tile sizes encountered errors such as:

`out of resource: shared memory`

### Best configuration

| Parameter | Best observed value |
|---|---:|
| BLOCK_M | 32 |
| BLOCK_N | 64 |
| num_warps | 4 |

### Best observed performance

| Batch | Sequence | PyTorch median (ms) | Best Triton median (ms) | Triton speed ratio |
|---:|---:|---:|---:|---:|
| 1 | 128 | 0.071323 | 0.459485 | 0.155x |
| 1 | 512 | 0.298470 | 5.148610 | 0.058x |
| 2 | 512 | 0.358783 | 10.243379 | 0.035x |

The best configuration did not change from the original configuration.

The tuned benchmark values differ from the initial attention benchmark because they were measured in a separate experimental run. They should be treated as separate benchmark datasets rather than combined into one measurement.

### Attention findings

The experiment demonstrated:

- Correct causal masking.
- Correct grouped-query head mapping.
- Online softmax implementation.
- Numerical agreement with the PyTorch reference.
- Tile configuration exploration.
- GPU shared-memory resource constraints.

However, the custom implementation remained substantially slower than PyTorch SDPA.

Potential optimization opportunities include better reuse of shared key/value data across grouped query heads and a more efficient GQA-aware kernel design.

### Attention conclusion

The custom Triton attention kernel is a correctness-oriented implementation and not a performance improvement over PyTorch SDPA.

No attention speedup is claimed.

The negative performance result is retained because it identifies the limitations of the current implementation and provides a baseline for future kernel development.

---

# 5. Consolidated Findings

| Operation | Correctness | Performance finding | Outcome |
|---|---|---|---|
| RMSNorm | Passed | Triton faster than native PyTorch under tested CUDA Graph workloads | Positive |
| RoPE | Passed against Qwen2.5 | Triton faster across all five tested workloads | Positive |
| Causal GQA Attention | Passed | Triton slower than PyTorch SDPA | No speedup |

## Key numerical findings

### RMSNorm

- Six workload shapes passed correctness.
- Six CUDA Graph workloads showed Triton speedups.
- Mean of the six measured speedup ratios: approximately 1.38x.
- Warp tuning identified workload-dependent launch configurations.

### RoPE

- Actual Qwen2.5 RoPE compatibility verified.
- Five CUDA Graph workloads passed.
- Mean of the five measured speedup ratios: approximately 5.40x.
- Maximum observed query/key absolute error: 0.00390625.

### Attention

- Five correctness workloads passed.
- Eighteen tile configuration-workload combinations evaluated.
- Nine successfully benchmarked configurations.
- Nine configurations failed compilation due to shared-memory limits.
- Original tile configuration remained the fastest.
- No speedup over PyTorch SDPA.

---

# 6. Limitations and Interpretation

Several limitations should be considered when interpreting the results.

### 6.1 Standalone operator benchmarks

All reported performance numbers are standalone operator measurements.

They do not account for the full model execution pipeline, including:

- Model weight loading.
- Linear projections.
- Activation functions.
- KV-cache access.
- Memory allocation.
- Scheduler overhead.
- Request handling.
- Token generation.

### 6.2 CUDA Graph versus eager execution

CUDA Graph replay reduces Python launch overhead and changes the measured execution environment.

The ordinary eager benchmark and CUDA Graph benchmark results must therefore remain separate.

### 6.3 Hardware dependence

All results were collected on a Tesla T4.

Kernel performance can change with:

- GPU architecture.
- Available shared memory.
- Register pressure.
- Warp configuration.
- Tensor dimensions.
- Precision.
- Compiler version.

The selected configurations should not be assumed optimal on other GPUs.

### 6.4 Reference implementation differences

The RMSNorm experiment demonstrates that the choice of reference matters.

A fused Triton kernel can outperform an unfused eager implementation while still being slower than native PyTorch RMSNorm.

Similarly, PyTorch SDPA may dispatch to highly optimized attention implementations.

### 6.5 Attention implementation limitations

The current attention kernel processes individual query heads separately.

It does not fully exploit shared key/value reuse across all query heads in a GQA group.

The current implementation is not a production FlashAttention or PagedAttention replacement.

### 6.6 No end-to-end speedup claim

The experiments do not establish improvements in:

- Complete model throughput.
- Time to first token.
- Inter-token latency.
- Request-level P95 latency.
- Concurrent serving performance.

These require integration into the inference engine and end-to-end evaluation.

---

# 7. Results and Artifacts

The Phase 7 experiments produce CSV benchmark results, correctness reports, JSON metadata and a consolidated archive.

Expected result organization:

```text
results/
└── phase7/
    ├── rmsnorm/
    │   ├── rmsnorm_benchmark.csv
    │   ├── rmsnorm_correctness.csv
    │   ├── rmsnorm_native_correctness.csv
    │   ├── rmsnorm_three_way_comparison.csv
    │   ├── rmsnorm_warp_tuning.csv
    │   ├── rmsnorm_cuda_graph_comparison.csv
    │   └── rmsnorm_metadata.json
    │
    ├── rope/
    │   ├── rope_correctness.csv
    │   └── rope_benchmark.csv
    │
    ├── rope_qwen/
    │   ├── qwen_rope_cuda_graph_comparison.csv
    │   ├── qwen_rope_correctness.csv
    │   └── qwen_rope_metadata.json
    │
    ├── attention/
    │   ├── attention_cuda_graph_comparison.csv
    │   ├── attention_metadata.json
    │   ├── attention_tile_tuning.csv
    │   ├── attention_best_tile_configs.csv
    │   └── attention_tuning_metadata.json
    │
    └── README.md
```

The exact filenames should match the files produced by the final notebook run. The directory structure above is the intended organization, not a claim that every file was generated by the original experiment.

---

# 8. Final Conclusion

Phase 7 explored the implementation and optimization of three important transformer GPU operations using Triton.

The RMSNorm experiment demonstrated numerical correctness and lower measured latency than native PyTorch under CUDA Graph replay.

The RoPE experiment demonstrated compatibility with the actual Qwen2.5 rotary embedding implementation and substantial standalone latency improvements across the tested workloads.

The causal GQA attention experiment demonstrated a correct tiled online-softmax implementation, but its performance remained significantly behind PyTorch SDPA despite causal-loop and tile configuration tuning.

The most important engineering findings are:

1. Kernel correctness and kernel performance are separate challenges.
2. Fused implementations can reduce execution overhead.
3. Benchmark methodology can materially change observed performance.
4. GPU resource constraints affect kernel design and launch configuration.
5. Hardware-specific tuning is necessary.
6. Standalone operator speedups must be validated through complete model execution.

**Phase 7 establishes a foundation for custom transformer GPU kernels.**

The next stage is to integrate the most promising implementations into the inference engine and determine whether the standalone improvements translate into measurable end-to-end inference benefits.