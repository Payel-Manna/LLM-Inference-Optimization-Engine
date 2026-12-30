# Phase 3 — Paged KV Cache: Implementation and Validation

## 1. Overview

Implemented a paged KV cache system and integrated it with Qwen2.5-1.5B-Instruct through a custom Hugging Face Cache adapter.

The implementation supports logical-to-physical block mapping, sequence-level cache management, token-level K/V storage, and logical KV gathering.

## 2. GPU Environment

| Property | Value |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Device | cuda:0 |
| Model | Qwen2.5-1.5B-Instruct |
| Model dtype | FP16 |
| Transformers | 5.20.2 |
| PyTorch | 2.11.0+cu130 |
| Model layers | 28 |
| KV heads | 2 |
| Head dimension | 128 |
| Block size | 16 tokens |
| Physical blocks | 256 |
| Maximum sequence length | 4096 |

## 3. Cache Configuration

- Physical cache capacity: 256 blocks.
- Block size: 16 tokens.
- Total token slots: 4096.
- Allocated storage: 112 MiB.
- Cache layout: paged K/V tensors.

## 4. Qwen Integration Correctness

Compared greedy generation from the custom PagedCacheAdapter against Hugging Face `generate()`.

### Initial integration test

| Metric | Result |
|---|---:|
| Prompt tokens | 12 |
| Generated tokens | 32 |
| Exact token match | PASS |
| Final cache length | 44 |
| Physical blocks allocated | 3 |
| Free blocks | 253 |

### Multi-prompt validation

| Case | Prompt tokens | Requested output tokens | Generated tokens | Exact match | Cache length |
|---|---:|---:|---:|---|---:|
| 1 | 5 | 1 | 1 | PASS | 5 |
| 2 | 9 | 10 | 10 | PASS | 18 |
| 3 | 8 | 32 | 32 | PASS | 39 |
| 4 | 20 | 64 | 64 | PASS | 83 |
| 5 | 18 | 100 | 100 | PASS | 117 |

Result: 5/5 cases passed.

## 5. Allocation Safety

### Physical block exhaustion

Used an allocator with four physical blocks.

- First allocation requested three blocks and succeeded.
- Second allocation requested two blocks when only one remained.
- Allocation correctly raised MemoryError.
- Allocator state remained unchanged after failure.

| Metric | After first allocation | After failed allocation |
|---|---:|---:|
| Allocated blocks | 3 | 3 |
| Free blocks | 1 | 1 |

All four blocks were successfully returned after release.

### Sequence allocation failure

The sequence creation test also verified that rejecting a request because the maximum active sequence count was reached did not leak physical blocks.

## 6. Local Unit Tests

Full local test suite:

**112 passed in 6.47 seconds.**

## 7. Implementation Components

- BlockAllocator
- BlockTable
- PagedKVCache
- PagedCacheManager
- Logical KV gathering
- Reference paged attention
- PagedCacheAdapter

## 8. Current Limitations

This implementation is a correctness-oriented paged KV storage system.

It does not yet implement:

- Fused PagedAttention CUDA/Triton kernels.
- Direct attention over physical KV blocks.
- Continuous batching.
- Concurrent request scheduling.
- Prefix sharing and reference-counted blocks.
- Multi-request batch inference through the adapter.

KV gathering currently reconstructs the logical K/V sequence before attention. Consequently, this implementation should not yet be described as a performance optimization over Hugging Face DynamicCache.

## 9. Conclusion

The paged KV cache was successfully integrated with Qwen2.5-1.5B-Instruct on a Tesla T4 GPU.

Greedy generation matched Hugging Face exactly across five different prompt and generation configurations. Physical block exhaustion and allocation rollback tests also passed.

**Phase 3 completed: Paged KV Storage and Qwen Integration.**