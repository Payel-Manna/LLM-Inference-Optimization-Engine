# Baseline Benchmark — NVIDIA T4

## Environment

- Model: Qwen/Qwen2.5-1.5B-Instruct
- GPU: NVIDIA Tesla T4
- Precision: FP16
- Framework: PyTorch + Hugging Face Transformers
- Generation: Greedy decoding
- Maximum generated tokens: 100
- Benchmark repetitions: 5
- Warmup runs: 1

## Baseline comparison

The baseline benchmark compares Hugging Face generation
against the project's manual prefill/decode implementation.

Both implementations use the same model and Hugging Face
KV cache implementation.

The initial results showed approximately:

- Hugging Face throughput: 29.19 tokens/sec
- Custom engine throughput: 28.90 tokens/sec
- Relative throughput difference: approximately -0.99%

The custom implementation was not faster in this initial
benchmark. This is an important baseline, not a performance
improvement claim.

## Latency profiling

The latency profile records:

- Time to first token (TTFT)
- Inter-token latency (ITL)
- P95 ITL
- Total generation latency
- Decode throughput

Initial diagnostic measurements:

- Median TTFT: 38.979 ms
- Median ITL: 33.652 ms
- P95 ITL: 35.808 ms
- Median total latency: 3390.906 ms
- Generated tokens: 100
- Approximate decode throughput: 29.43 tokens/sec

Note: ITL measurements synchronize CUDA after each decode
step. They are diagnostic measurements and should not be
treated as directly equivalent to end-to-end throughput.

## Files

- baseline_t4.csv: Initial HF versus custom engine comparison.
- latency_profile_t4.csv: TTFT and ITL profiling results.