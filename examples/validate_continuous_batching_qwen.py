"""GPU integration check for continuous batching with Qwen2.5-1.5B-Instruct.

Run this on Kaggle/Colab with a CUDA GPU after installing the project
requirements. It compares the engine's generated token IDs with independent
Hugging Face greedy generation for prompts of different lengths.
"""

from __future__ import annotations

import time

import torch

from src.config import EngineConfig
from src.engine.continuous_batching_engine import ContinuousBatchingEngine
from src.memory.block_allocator import BlockAllocator
from src.memory.kv_cache_config import KVCacheConfig
from src.memory.paged_cache_manager import PagedCacheManager
from src.memory.paged_kv_cache import PagedKVCache
from src.model_loader import ModelLoader
from src.scheduler.admission_controller import AdmissionController
from src.scheduler.iteration_scheduler import IterationScheduler
from src.scheduler.request import Request
from src.tokenizer import Tokenizer


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPTS = [
    "Explain why key-value caching speeds up autoregressive decoding.",
    "What is continuous batching in language model serving?",
    "Describe the difference between prefill and decode.",
]
MAX_NEW_TOKENS = 16
MAX_ACTIVE = 8
MAX_SEQUENCE_LENGTH = 2048
NUM_BLOCKS = 512
BLOCK_SIZE = 16


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This integration check is intended for a CUDA GPU.")

    config = EngineConfig(model_id=MODEL_ID, device="cuda")
    model = ModelLoader(config).load()
    tokenizer = Tokenizer(MODEL_ID)
    model_config = model.config
    model_dtype = next(model.parameters()).dtype
    dtype_bytes = torch.empty((), dtype=model_dtype).element_size()
    head_dim = model_config.hidden_size // model_config.num_attention_heads

    kv_config = KVCacheConfig(
        num_layers=model_config.num_hidden_layers,
        num_kv_heads=model_config.num_key_value_heads,
        head_dim=head_dim,
        dtype_bytes=dtype_bytes,
        max_batch_size=MAX_ACTIVE,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
    )
    allocator = BlockAllocator(NUM_BLOCKS, BLOCK_SIZE)
    cache = PagedKVCache(kv_config, allocator, device="cuda", dtype=model_dtype)
    manager = PagedCacheManager(kv_config, allocator, cache)
    scheduler = IterationScheduler(
        AdmissionController(
            max_active_requests=MAX_ACTIVE,
            max_reserved_tokens=MAX_ACTIVE * MAX_SEQUENCE_LENGTH,
        ),
        max_prefill_requests_per_iteration=MAX_ACTIVE,
    )
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=tokenizer.tokenizer,
        cache_manager=manager,
        scheduler=scheduler,
        pad_token_id=tokenizer.tokenizer.pad_token_id,
        eos_token_ids=tokenizer.tokenizer.eos_token_id,
        device="cuda",
    )

    requests = []
    for index, prompt in enumerate(PROMPTS):
        encoded = tokenizer.encode(prompt)
        request = Request(
            request_id=f"qwen-{index}",
            prompt_token_ids=tuple(encoded["input_ids"][0].tolist()),
            max_new_tokens=MAX_NEW_TOKENS,
        )
        requests.append(request)

    # Prefill only the first two requests. Submit the third after this
    # iteration so it genuinely joins while the first two are decoding.
    for request in requests[:2]:
        if not engine.submit(request):
            raise RuntimeError(f"Admission unexpectedly rejected {request.request_id}.")

    first_two = engine.run_iteration()
    if first_two.prefill_request_ids != ("qwen-0", "qwen-1"):
        raise AssertionError(f"Unexpected initial prefill batch: {first_two}")
    if not engine.submit(requests[2]):
        raise RuntimeError("Admission unexpectedly rejected the joining request.")

    torch.cuda.synchronize()
    start = time.perf_counter()
    completed = engine.run_until_idle()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    all_match = True
    for prompt, request in zip(PROMPTS, requests):
        encoded = tokenizer.encode(prompt)
        input_ids = encoded["input_ids"].to("cuda")
        attention_mask = encoded["attention_mask"].to("cuda")
        with torch.inference_mode():
            reference = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.tokenizer.pad_token_id,
                eos_token_id=tokenizer.tokenizer.eos_token_id,
                use_cache=True,
            )
        reference_tokens = reference[0, input_ids.shape[1]:].tolist()
        exact = request.generated_token_ids == reference_tokens
        all_match = all_match and exact
        print({
            "request_id": request.request_id,
            "prompt_tokens": request.prompt_length,
            "engine_tokens": len(request.generated_token_ids),
            "reference_tokens": len(reference_tokens),
            "exact_match": exact,
        })

    print({
        "elapsed_seconds_after_initial_iteration": round(elapsed, 4),
        "active_sequences_after_completion": manager.get_stats().active_sequences,
        "allocated_blocks_after_completion": allocator.allocated_count,
        "all_exact_matches": all_match,
        "completed_requests": len(completed),
    })

    if not all_match:
        raise AssertionError("Continuous batching output differs from independent greedy generation.")
    if manager.active_sequence_ids or allocator.allocated_count:
        raise AssertionError("Paged KV memory was not fully released.")


if __name__ == "__main__":
    main()
