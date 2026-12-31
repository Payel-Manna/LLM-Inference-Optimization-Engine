# Phase 4 — Continuous Batching

## Scope

Phase 4 turns the existing request lifecycle, admission controller, iteration
scheduler and batch builder into a synchronous, iteration-level batched
inference path backed by independent paged KV sequences.

## Implemented

- `PagedKVCache.gather_batch`: gathers independent block tables into padded
  `[batch, kv_heads, max_sequence_length, head_dim]` K/V tensors and returns
  per-row sequence lengths.
- `BatchedPagedCacheAdapter`: Hugging Face Cache adapter for variable-length
  left-padded prefill and one-token-per-request decode. It compacts prefill KV
  states into each request's own block table, gathers dense padded K/V for the
  model, validates layer order, and rolls back sequence lengths on failed
  reservations or interrupted model forwards.
- `ContinuousBatchingEngine`: batches incoming prefill requests and active
  decode requests independently in each scheduler iteration. New requests can
  join while older requests continue decoding. First generated tokens are
  sampled from prefill logits; subsequent tokens are generated in decode
  batches.
- Lifecycle integration: completion, cancellation, allocation failure and
  model-forward failure release admission reservations and physical KV blocks.
- Capacity validation: admission capacity cannot exceed paged-cache sequence
  capacity, and requests whose prompt plus output budget exceeds the maximum
  sequence length are rejected before admission.
- GPU integration script:
  `examples/validate_continuous_batching_qwen.py`.

## Correctness tests

Run from the project root:

```bash
PYTHONPATH=. python -m pytest -q
```

The local CPU suite currently contains 195 tests. It includes synthetic model
integration tests for variable prompt lengths, requests joining during decode,
completion cleanup, cancellation cleanup, model failures, allocation rollback,
and per-request KV isolation.

## Important implementation boundary

This is iteration-level continuous batching, not asynchronous GPU execution.
Prefill and decode are separate batched model forwards in a scheduler iteration.
The adapter gathers paged K/V into dense padded tensors because the model still
uses the standard Hugging Face attention implementation. This is not a fused
PagedAttention kernel and no speedup is claimed yet.

## GPU validation still required

Run the Qwen integration script on Kaggle with the Tesla T4 environment. It
compares each request's token IDs against independent Hugging Face greedy
generation and verifies that all physical KV blocks are released afterward.
The local synthetic tests do not replace this model/version-specific GPU check.
