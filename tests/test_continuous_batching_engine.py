from types import SimpleNamespace

import torch

from src.engine.continuous_batching_engine import ContinuousBatchingEngine
from src.memory.block_allocator import BlockAllocator
from src.memory.kv_cache_config import KVCacheConfig
from src.memory.paged_cache_manager import PagedCacheManager
from src.memory.paged_kv_cache import PagedKVCache
from src.scheduler.admission_controller import AdmissionController
from src.scheduler.iteration_scheduler import IterationScheduler
from src.scheduler.request import Request, RequestStatus


class FakeTokenizer:
    eos_token_id = 63


class FakeCausalModel(torch.nn.Module):
    """Tiny deterministic model that exercises the Hugging Face Cache protocol."""

    def __init__(self, fail=False):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.forward_batches = []
        self.fail = fail

    def forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        use_cache=True,
    ):
        if self.fail:
            raise RuntimeError("synthetic model failure")

        batch_size, query_length = input_ids.shape
        self.forward_batches.append((batch_size, query_length))

        token_values = input_ids.to(dtype=torch.float32)
        positions = position_ids.to(dtype=torch.float32)
        keys = torch.stack((token_values, positions), dim=-1).unsqueeze(1)
        values = keys + 100.0

        for layer_idx in range(2):
            past_key_values.update(
                keys + layer_idx * 10,
                values + layer_idx * 10,
                layer_idx,
            )

        vocab_size = 64
        logits = torch.zeros(
            (batch_size, query_length, vocab_size),
            dtype=torch.float32,
            device=input_ids.device,
        )
        next_ids = (input_ids[:, -1] + 1) % vocab_size
        logits[torch.arange(batch_size, device=input_ids.device), -1, next_ids] = 1.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def make_engine(model=None, max_active=4, max_prefill=2, num_blocks=64):
    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=1,
        head_dim=2,
        dtype_bytes=4,
        max_batch_size=max_active,
        max_sequence_length=32,
    )
    allocator = BlockAllocator(num_blocks=num_blocks, block_size=4)
    cache = PagedKVCache(config, allocator, device="cpu", dtype=torch.float32)
    manager = PagedCacheManager(config, allocator, cache)
    admission = AdmissionController(max_active_requests=max_active, max_reserved_tokens=128)
    scheduler = IterationScheduler(admission, max_prefill_requests_per_iteration=max_prefill)
    model = model or FakeCausalModel()
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=FakeTokenizer(),
        cache_manager=manager,
        scheduler=scheduler,
        pad_token_id=0,
        device="cpu",
    )
    return engine, manager, model


def request(request_id, prompt, max_new_tokens=3):
    return Request(request_id, tuple(prompt), max_new_tokens)


def test_batches_prefill_and_decode_while_new_requests_join():
    engine, manager, model = make_engine()
    a = request("A", [1, 2, 3])
    b = request("B", [5, 6])
    c = request("C", [10, 11, 12, 13])

    assert engine.submit(a)
    assert engine.submit(b)
    first = engine.run_iteration()
    assert first.prefill_request_ids == ("A", "B")
    assert first.decode_request_ids == ()
    assert model.forward_batches[-1] == (2, 3)
    assert a.generated_token_ids == [4]
    assert b.generated_token_ids == [7]

    # C joins while A and B are already decoding.
    assert engine.submit(c)
    second = engine.run_iteration()
    assert second.prefill_request_ids == ("C",)
    assert second.decode_request_ids == ("A", "B")
    assert model.forward_batches[-2:] == [(1, 4), (2, 1)]
    assert c.generated_token_ids == [14]
    assert a.generated_token_ids == [4, 5]
    assert b.generated_token_ids == [7, 8]

    assert manager.active_sequence_ids == ("A", "B", "C")
    assert manager.get_sequence_length("A") == 4
    assert manager.get_sequence_length("B") == 3
    assert manager.get_sequence_length("C") == 4


def test_requests_complete_and_release_all_paged_kv_memory():
    engine, manager, _ = make_engine()
    a = request("A", [1, 2], max_new_tokens=3)
    b = request("B", [8], max_new_tokens=2)
    engine.submit(a)
    engine.submit(b)

    results = engine.run_until_idle()

    assert results["A"].status == RequestStatus.COMPLETED
    assert results["B"].status == RequestStatus.COMPLETED
    assert len(a.generated_token_ids) == 3
    assert len(b.generated_token_ids) == 2
    assert manager.active_sequence_ids == ()
    assert manager.allocator.allocated_count == 0
    assert engine.scheduler.active_requests == 0


def test_cancellation_releases_running_request_cache():
    engine, manager, _ = make_engine()
    a = request("A", [1, 2], max_new_tokens=8)
    b = request("B", [3, 4], max_new_tokens=8)
    engine.submit(a)
    engine.submit(b)
    engine.run_iteration()

    assert manager.active_sequence_ids == ("A", "B")
    assert engine.cancel("A") is True
    assert a.status == RequestStatus.CANCELLED
    assert manager.active_sequence_ids == ("B",)
    assert engine.scheduler.active_requests == 1


def test_prefill_failure_marks_requests_failed_and_releases_cache():
    engine, manager, _ = make_engine(model=FakeCausalModel(fail=True))
    a = request("A", [1, 2])
    b = request("B", [3, 4])
    engine.submit(a)
    engine.submit(b)

    result = engine.run_iteration()

    assert set(result.failed_request_ids) == {"A", "B"}
    assert a.status == RequestStatus.FAILED
    assert b.status == RequestStatus.FAILED
    assert manager.active_sequence_ids == ()
    assert manager.allocator.allocated_count == 0


def test_admission_capacity_cannot_exceed_paged_cache_sequence_capacity():
    config = KVCacheConfig(2, 1, 2, 4, 1, 32)
    allocator = BlockAllocator(8, 4)
    cache = PagedKVCache(config, allocator, device="cpu", dtype=torch.float32)
    manager = PagedCacheManager(config, allocator, cache)
    scheduler = IterationScheduler(AdmissionController(2, 64))

    try:
        ContinuousBatchingEngine(
            FakeCausalModel(), FakeTokenizer(), manager, scheduler, pad_token_id=0
        )
    except ValueError as exc:
        assert "max_batch_size" in str(exc)
    else:
        raise AssertionError("Expected incompatible capacities to be rejected")


def test_request_exceeding_cache_sequence_capacity_is_rejected_before_admission():
    engine, _, _ = make_engine()
    oversized = request("too-long", [1] * 30, max_new_tokens=3)
    try:
        engine.submit(oversized)
    except ValueError as exc:
        assert "max_sequence_length" in str(exc)
    else:
        raise AssertionError("Expected oversized request to be rejected")
    assert engine.scheduler.active_requests == 0


def test_decode_failure_releases_request_cache_and_admission():
    engine, manager, model = make_engine()
    a = request("A", [1, 2], max_new_tokens=5)
    assert engine.submit(a)
    engine.run_iteration()
    assert manager.active_sequence_ids == ("A",)

    model.fail = True
    result = engine.run_iteration()

    assert result.failed_request_ids == ("A",)
    assert a.status == RequestStatus.FAILED
    assert manager.active_sequence_ids == ()
    assert manager.allocator.allocated_count == 0
    assert engine.scheduler.active_requests == 0
