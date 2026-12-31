# Phase 4 — Continuous Batching

## 1. Overview

Phase 4 implements synchronous, iteration-level continuous batching using independent paged KV-cache sequences.

The objective is to move beyond single-request inference and support multiple requests sharing batched model execution while maintaining independent request lifecycles and KV-cache allocations.

The implementation supports:

- Batched prefill for incoming requests.
- Batched decode for active requests.
- New requests joining while existing requests continue decoding.
- Independent paged KV-cache storage for each sequence.
- Request completion, cancellation, and failure cleanup.
- GPU-backed inference using Qwen2.5-1.5B-Instruct.

This phase builds on the request lifecycle, admission controller, iteration scheduler, batch builder, and paged KV-cache infrastructure developed in previous phases.

---

## 2. Architecture and Implemented Components

### 2.1 Paged KV Batch Gathering

File: `src/memory/paged_kv_cache.py`

Implemented `PagedKVCache.gather_batch`.

Responsibilities:

- Gathers independent block tables into batched K/V tensors.
- Supports variable-length sequences.
- Pads gathered tensors to the maximum sequence length in the batch.
- Returns per-request sequence lengths.
- Maintains independent physical KV allocations for each sequence.

Output tensor layout:

`[batch, num_kv_heads, max_sequence_length, head_dim]`

### 2.2 BatchedPagedCacheAdapter

File: `src/memory/batched_paged_cache_adapter.py`

Implemented a Hugging Face Cache adapter supporting batched paged KV storage.

Features:

- Variable-length, left-padded prefill.
- One-token-per-request decode.
- Compaction of prefill KV states into individual request block tables.
- Dense padded K/V gathering for standard Hugging Face attention.
- Layer-order validation.
- Rollback of sequence lengths on failed reservations or interrupted model forwards.
- Independent cache state for multiple requests.

The adapter allows the existing Hugging Face model implementation to operate with the project's paged KV storage without requiring a custom attention kernel.

### 2.3 ContinuousBatchingEngine

File: `src/engine/continuous_batching_engine.py`

Implemented the iteration-level continuous batching engine.

Responsibilities:

- Collects incoming prefill requests.
- Executes batched prefill.
- Maintains active decode requests.
- Executes batched decode iterations.
- Allows new requests to join while older requests continue decoding.
- Extracts first generated tokens from prefill logits.
- Generates subsequent tokens through batched decode.
- Maintains independent request states.

Prefill and decode are handled as separate batched model forwards within scheduler iterations.

### 2.4 Lifecycle and Resource Management

Integrated request lifecycle management with admission control and paged KV-cache allocation.

Implemented handling for:

- Request completion.
- Request cancellation.
- Allocation failures.
- Model-forward failures.
- Admission reservation release.
- Physical KV-block cleanup.
- Sequence capacity validation.

Requests whose prompt and requested output budget exceed the configured maximum sequence length are rejected before admission.

The engine also ensures that admission capacity does not exceed the available paged-cache sequence capacity.

### 2.5 CUDA Device Compatibility

File: `src/memory/paged_kv_cache.py`

A CUDA device mismatch was identified during real-model GPU integration.

The issue occurred because:

- Cache device was represented as `cuda`.
- Incoming model tensors were represented as `cuda:0`.
- PyTorch device equality checks treated these representations as different.

Permanent fix:

- Normalize generic CUDA device specifications to the explicit active CUDA device.
- Allocate cache tensors using the normalized device.
- Preserve strict device validation.

A CUDA regression test was added to:

`tests/test_paged_kv_cache.py`

Test:

`test_generic_cuda_device_is_normalized_and_accepts_cuda_tensors`

The test verifies:

1. Generic CUDA device normalization.
2. Cache storage device consistency.
3. Successful writing of CUDA key/value tensors.
4. Correct reading of the stored values.

---

## 3. Automated Correctness Testing

### 3.1 Local CPU Test Suite

Environment: Ubuntu, CPU-only.

Command:

```bash
pytest -q
```

Result:

- 195 passed.
- 1 skipped.
- 0 failed.

The skipped test requires CUDA hardware.

### 3.2 Kaggle GPU Test Suite

Environment: Kaggle GPU runtime.

Command:

```bash
PYTHONPATH=. pytest -q
```

Result:

- 196 passed.
- 0 failed.
- 0 skipped.

All tests, including the CUDA device-normalization regression test, executed successfully.

### 3.3 Test Coverage

The automated tests cover:

- Variable-length batched prefill.
- Multiple active decode requests.
- Requests joining during decoding.
- Independent per-request KV-cache storage.
- Batched KV gathering.
- Request completion cleanup.
- Cancellation cleanup.
- Model-forward failure handling.
- Allocation failure and rollback.
- Admission capacity validation.
- CUDA device normalization.

---

## 4. Real-Model GPU Integration Validation

Synthetic model tests were supplemented with real-model integration testing on Kaggle.

### 4.1 Runtime Configuration

| Parameter | Configuration |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| Hardware | NVIDIA Tesla T4 |
| Execution device | CUDA |
| Precision | FP16 |
| Inference framework | Hugging Face Transformers |
| Validation script | `examples/validate_continuous_batching_qwen.py` |

### 4.2 Validation Methodology

Three requests were submitted to the continuous batching engine.

The first two requests entered the initial prefill iteration.

The third request was submitted while the first two requests were already decoding.

This verifies that the engine can admit new requests during ongoing generation rather than requiring all requests to be present before the first prefill.

For correctness verification:

1. Each request was executed through the continuous batching engine.
2. Independent Hugging Face greedy generation was performed for reference.
3. Generated token IDs were compared.
4. Request completion states were inspected.
5. Active sequence and physical KV-block counts were checked after completion.

### 4.3 Token-Level Correctness Results

| Request | Prompt Tokens | Generated Tokens | Reference Tokens | Exact Match |
|---|---:|---:|---:|---|
| qwen-0 | 13 | 16 | 16 | True |
| qwen-1 | 9 | 16 | 16 | True |
| qwen-2 | 9 | 16 | 16 | True |

Result:

**3 out of 3 requests produced exact token-level matches with independent Hugging Face greedy generation.**

All three requests reached the `COMPLETED` state.

### 4.4 Resource Cleanup Results

| Metric | Final Value |
|---|---:|
| Completed requests | 3 |
| Active sequences after completion | 0 |
| Allocated KV blocks after completion | 0 |
| Elapsed time after initial iteration | 1.2052 seconds |

All request-specific KV allocations were released after completion.

The elapsed time is the value reported by the integration script. It is not a controlled throughput benchmark and should not be interpreted as a performance improvement.

---

## 5. Important Implementation Boundaries

The current implementation is a correctness-first, synchronous, iteration-level continuous batching engine.

The following limitations remain:

1. Prefill and decode execute as separate batched model forwards.
2. Paged KV data is gathered into dense padded tensors before standard Hugging Face attention.
3. No fused PagedAttention CUDA or Triton kernel has been implemented.
4. No asynchronous HTTP serving layer has been integrated.
5. Multi-GPU execution is not implemented.
6. No throughput improvement over Hugging Face or vLLM has been established.
7. Performance under increasing concurrency still requires systematic benchmarking.

The current implementation demonstrates functional continuous batching and correct paged KV-cache management, not production-level inference performance.

---

## 6. Phase 4 Final Results

| Validation | Result |
|---|---|
| Local CPU tests | 195 passed, 1 skipped |
| Kaggle GPU tests | 196 passed |
| CUDA regression test | Passed |
| Qwen integration requests | 3 completed |
| Exact token matches | 3/3 |
| Active sequences after completion | 0 |
| Allocated KV blocks after completion | 0 |
| Request joining during decode | Validated |

### Completion Status

**Phase 4 implementation and correctness validation completed.**

The engine now supports iteration-level continuous batching with independent paged KV-cache sequences, variable-length prefill, batched decoding, dynamic request admission, and lifecycle-based memory cleanup.

Real-model GPU validation confirms exact token-level agreement with independent Hugging Face greedy generation for all three tested requests.

The implementation provides the foundation for subsequent performance benchmarking, optimization, and serving integration.

---

## 7. Next Development Stage

### Phase 5 — Performance Benchmarking and Optimization

The next phase will establish reproducible performance comparisons between:

1. Hugging Face baseline generation.
2. The project's single-request inference engine.
3. The project's continuous batching engine.

The planned measurements include:

- Time to First Token (TTFT).
- Inter-Token Latency (ITL).
- Output tokens per second.
- Aggregate throughput.
- Requests per second.
- P50 and P95 latency.
- GPU memory utilization.
- Performance under increasing request concurrency.

The objective is to identify actual performance bottlenecks and quantify the benefits and limitations of continuous batching before implementing further optimizations.