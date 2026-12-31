# LLM Inference Optimization Engine

A correctness-first educational inference engine exploring prefill/decode,
KV-cache allocation, paged KV storage, request scheduling and continuous
batching.

## Current capabilities

- Hugging Face causal-LM loading and manual greedy prefill/decode.
- Static and paged KV-cache storage, allocation and logical sequence mapping.
- Reference paged-attention implementation.
- Request lifecycle, FIFO admission queue, logical token admission control and
  iteration scheduler.
- Batched prefill/decode input construction.
- Synchronous iteration-level continuous batching backed by independent paged
  KV sequences (`ContinuousBatchingEngine`).

## Run the CPU test suite

```bash
python -m pytest -q
```

The cache and scheduler tests are CPU-compatible. Model-specific GPU validation
uses Qwen2.5-1.5B-Instruct on a CUDA runtime:

```bash
python examples/validate_continuous_batching_qwen.py
```

See `results/phase4_continuous_batching.md` for the Phase 4 design, scope and
validation boundary.

## Current limitations

- The engine is synchronous and single-process; it does not provide concurrent
  request threads, async HTTP streaming or multi-GPU scheduling.
- Prefill and decode are separately batched forwards per scheduler iteration.
- Paged K/V is gathered into dense padded tensors for standard Hugging Face
  attention. No fused PagedAttention/Triton kernel is implemented.
- Greedy decoding is implemented in the continuous-batching engine. Sampling,
  beam search and speculative decoding are out of scope for this phase.
