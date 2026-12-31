import pytest
import torch

from src.memory.block_allocator import BlockAllocator
from src.memory.kv_cache_config import KVCacheConfig
from src.memory.paged_cache_manager import PagedCacheManager
from src.memory.paged_kv_cache import PagedKVCache
from src.memory.batched_paged_cache_adapter import BatchedPagedCacheAdapter


def make_manager(num_blocks=16, max_batch_size=4):
    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=1,
        head_dim=2,
        dtype_bytes=4,
        max_batch_size=max_batch_size,
        max_sequence_length=32,
    )
    allocator = BlockAllocator(num_blocks=num_blocks, block_size=4)
    cache = PagedKVCache(config, allocator, device="cpu", dtype=torch.float32)
    return PagedCacheManager(config, allocator, cache)


def test_batched_prefill_compacts_left_padding_into_independent_sequences():
    manager = make_manager()
    manager.create_sequence("A")
    manager.create_sequence("B")
    adapter = BatchedPagedCacheAdapter(manager, ("A", "B"), prompt_lengths=(2, 3))

    keys = torch.tensor(
        [
            [[[100.0, 100.0], [1.0, 1.1], [2.0, 2.1]]],
            [[[3.0, 3.1], [4.0, 4.1], [5.0, 5.1]]],
        ]
    )
    values = keys + 10

    returned_keys, returned_values = adapter.update(keys, values, layer_idx=0)
    adapter.update(keys + 20, values + 20, layer_idx=1)

    assert returned_keys.shape == (2, 1, 3, 2)
    assert manager.get_sequence_length("A") == 2
    assert manager.get_sequence_length("B") == 3

    key_a, _ = manager.read_token("A", 0, 0)
    key_b, _ = manager.read_token("B", 0, 0)
    assert torch.equal(key_a, keys[0:1, :, 1:2, :])
    assert torch.equal(key_b, keys[1:2, :, 0:1, :])
    assert torch.equal(returned_keys[0, :, 0, :], torch.zeros((1, 2)))
    assert torch.equal(returned_keys[0, :, 1:, :], keys[0, :, 1:, :])
    assert torch.equal(returned_values[1], values[1])


def test_batched_decode_appends_one_token_per_sequence_and_left_pads():
    manager = make_manager()
    manager.create_sequence("A", initial_tokens=2)
    manager.create_sequence("B", initial_tokens=4)

    # Initialize the pre-existing cache slots with distinguishable values.
    for sequence_id, length, base in (("A", 2, 10.0), ("B", 4, 20.0)):
        for position in range(length):
            tensor = torch.full((1, 1, 1, 2), base + position)
            manager.write_token(sequence_id, 0, position, tensor, tensor + 1)
            manager.write_token(sequence_id, 1, position, tensor + 2, tensor + 3)

    adapter = BatchedPagedCacheAdapter(manager, ("A", "B"))
    keys = torch.tensor([[[[31.0, 31.0]]], [[[41.0, 41.0]]]])
    values = keys + 1

    adapter.update(keys, values, layer_idx=0)
    gathered_keys, _ = adapter.update(keys + 10, values + 10, layer_idx=1)

    assert manager.get_sequence_length("A") == 3
    assert manager.get_sequence_length("B") == 5
    assert gathered_keys.shape == (2, 1, 5, 2)
    assert torch.equal(gathered_keys[0, :, :2, :], torch.zeros((1, 2, 2)))
    assert torch.equal(gathered_keys[0, :, -1:, :], keys[0] + 10)
    assert torch.equal(gathered_keys[1, :, -1:, :], keys[1] + 10)


def test_failed_multi_sequence_reservation_rolls_back_all_lengths_and_blocks():
    manager = make_manager(num_blocks=1)
    manager.create_sequence("A")
    manager.create_sequence("B")
    adapter = BatchedPagedCacheAdapter(manager, ("A", "B"), prompt_lengths=(3, 3))
    states = torch.ones((2, 1, 3, 2), dtype=torch.float32)

    with pytest.raises(MemoryError):
        adapter.update(states, states, layer_idx=0)

    assert manager.get_sequence_length("A") == 0
    assert manager.get_sequence_length("B") == 0
    assert manager.allocator.allocated_count == 0


def test_duplicate_and_unknown_sequence_ids_are_rejected():
    manager = make_manager()
    manager.create_sequence("A")

    with pytest.raises(ValueError, match="unique"):
        BatchedPagedCacheAdapter(manager, ("A", "A"))
    with pytest.raises(ValueError, match="Unknown sequence"):
        BatchedPagedCacheAdapter(manager, ("missing",))


def test_abort_update_rolls_back_lengths_after_partial_layer_execution():
    manager = make_manager()
    manager.create_sequence("A")
    manager.create_sequence("B")
    adapter = BatchedPagedCacheAdapter(manager, ("A", "B"), prompt_lengths=(2, 3))
    states = torch.ones((2, 1, 3, 2), dtype=torch.float32)

    adapter.update(states, states, layer_idx=0)
    assert manager.get_sequence_length("A") == 2
    assert manager.get_sequence_length("B") == 3

    adapter.abort_update()

    assert manager.get_sequence_length("A") == 0
    assert manager.get_sequence_length("B") == 0
    assert manager.allocator.allocated_count == 0
