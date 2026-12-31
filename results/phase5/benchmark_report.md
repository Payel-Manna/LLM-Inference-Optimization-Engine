# Benchmark Report

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Warmup runs per implementation and prompt: 1
- Measured repetitions per implementation and prompt: 5
- All generated outputs match: **True**

## Results

### kv_cache

- Prompt tokens: 15
- Maximum new tokens: 100
- Exact output match: **True**

| Metric | Hugging Face | Custom engine |
|---|---:|---:|
| Median latency (s) | 3.5616 | 3.5846 |
| P95 latency (s) | 3.5953 | 3.6085 |
| Aggregate throughput (tokens/s) | 28.07 | 27.90 |
| Peak GPU memory (bytes) | 6192512000 | 6196862976 |

- Custom-engine median latency change vs HF: +0.65%
- Custom-engine aggregate throughput change vs HF: -0.61%

### continuous_batching

- Prompt tokens: 11
- Maximum new tokens: 100
- Exact output match: **True**

| Metric | Hugging Face | Custom engine |
|---|---:|---:|
| Median latency (s) | 3.5282 | 3.5620 |
| P95 latency (s) | 3.5828 | 3.6372 |
| Aggregate throughput (tokens/s) | 28.22 | 28.01 |
| Peak GPU memory (bytes) | 6192315392 | 6195450880 |

- Custom-engine median latency change vs HF: +0.96%
- Custom-engine aggregate throughput change vs HF: -0.73%

### inference_architecture

- Prompt tokens: 12
- Maximum new tokens: 100
- Exact output match: **True**

| Metric | Hugging Face | Custom engine |
|---|---:|---:|
| Median latency (s) | 3.5493 | 3.5627 |
| P95 latency (s) | 3.5935 | 3.5936 |
| Aggregate throughput (tokens/s) | 28.19 | 28.09 |
| Peak GPU memory (bytes) | 6192364544 | 6195803648 |

- Custom-engine median latency change vs HF: +0.38%
- Custom-engine aggregate throughput change vs HF: -0.36%

## Methodology and interpretation

- Each implementation uses the same tokenized prompt and generation limit.
- Both implementations use greedy generation.
- Warmup runs are excluded from measured results.
- Latency is measured around the complete generation call.
- CUDA synchronization is performed by each runner before and after generation.
- Peak GPU memory is the maximum allocated memory observed during a run.
- Exact token equality is checked between corresponding measured runs.
- Negative throughput change means the custom engine is slower in this measurement.
- These results describe this workload and environment; they do not establish general performance superiority.
