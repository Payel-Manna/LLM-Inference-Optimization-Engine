
import pytest
import torch

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.block_allocator import BlockAllocator
from src.memory.paged_kv_cache import PagedKVCache
from src.memory.paged_cache_manager import PagedCacheManager


@pytest.fixture
def setup_manager():

    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        dtype_bytes=2,
        max_batch_size=4,
        max_sequence_length=64,
    )

    allocator = BlockAllocator(
        num_blocks=20,
        block_size=16,
    )

    cache = PagedKVCache(
        config=config,
        allocator=allocator,
        device="cpu",
        dtype=torch.float16,
    )

    manager = PagedCacheManager(
        config=config,
        allocator=allocator,
        cache=cache,
    )

    return config, allocator, cache, manager


def make_tensor(value):

    return torch.full(
        (1, 2, 1, 4),
        value,
        dtype=torch.float16,
    )


def test_create_sequence(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A")

    assert manager.active_sequence_ids == ("A",)
    assert manager.get_sequence_length("A") == 0


def test_create_sequence_with_initial_tokens(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=40)

    assert manager.get_sequence_length("A") == 40
    assert manager.get_block_table("A").num_blocks == 3
    assert allocator.allocated_count == 3


def test_duplicate_sequence_rejected(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A")

    with pytest.raises(ValueError):
        manager.create_sequence("A")


def test_empty_sequence_id_rejected(setup_manager):

    config, allocator, cache, manager = setup_manager

    with pytest.raises(ValueError):
        manager.create_sequence("")


def test_active_sequence_limit(setup_manager):

    config, allocator, cache, manager = setup_manager

    for sequence_id in ["A", "B", "C", "D"]:
        manager.create_sequence(sequence_id)

    with pytest.raises(MemoryError):
        manager.create_sequence("E")


def test_append_tokens(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A")

    manager.append_tokens("A", 10)

    assert manager.get_sequence_length("A") == 10
    assert allocator.allocated_count == 1


def test_append_allocates_new_block(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=16)

    manager.append_tokens("A", 1)

    assert manager.get_sequence_length("A") == 17
    assert allocator.allocated_count == 2


def test_multiple_sequences_share_pool(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=40)
    manager.create_sequence("B", initial_tokens=20)
    manager.create_sequence("C", initial_tokens=55)

    assert allocator.allocated_count == 9
    assert allocator.free_count == 11

    assert manager.get_stats().total_tokens == 115


def test_sequence_tables_have_distinct_blocks(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=32)
    manager.create_sequence("B", initial_tokens=32)

    blocks_a = set(manager.get_block_table("A").block_ids)
    blocks_b = set(manager.get_block_table("B").block_ids)

    assert blocks_a.isdisjoint(blocks_b)


def test_write_and_read_token(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=8)

    key = make_tensor(3.0)
    value = make_tensor(7.0)

    manager.write_token("A", 0, 5, key, value)

    actual_key, actual_value = manager.read_token("A", 0, 5)

    assert torch.equal(actual_key, key)
    assert torch.equal(actual_value, value)


def test_sequences_have_independent_kv_storage(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=8)
    manager.create_sequence("B", initial_tokens=8)

    key_a = make_tensor(2.0)
    value_a = make_tensor(3.0)

    key_b = make_tensor(8.0)
    value_b = make_tensor(9.0)

    manager.write_token("A", 0, 0, key_a, value_a)
    manager.write_token("B", 0, 0, key_b, value_b)

    actual_key_a, actual_value_a = manager.read_token("A", 0, 0)
    actual_key_b, actual_value_b = manager.read_token("B", 0, 0)

    assert torch.equal(actual_key_a, key_a)
    assert torch.equal(actual_value_a, value_a)

    assert torch.equal(actual_key_b, key_b)
    assert torch.equal(actual_value_b, value_b)


def test_release_sequence(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=40)

    assert allocator.allocated_count == 3

    manager.release_sequence("A")

    assert allocator.allocated_count == 0
    assert allocator.free_count == 20
    assert manager.active_sequence_ids == ()


def test_release_one_sequence_preserves_another(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=32)
    manager.create_sequence("B", initial_tokens=48)

    manager.release_sequence("A")

    assert manager.get_sequence_length("B") == 48
    assert manager.get_block_table("B").num_blocks == 3
    assert allocator.allocated_count == 3


def test_unknown_sequence_rejected(setup_manager):

    config, allocator, cache, manager = setup_manager

    with pytest.raises(KeyError):
        manager.get_sequence_length("UNKNOWN")


def test_maximum_sequence_length(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=64)

    with pytest.raises(ValueError):
        manager.append_tokens("A", 1)

    assert manager.get_sequence_length("A") == 64


def test_initial_tokens_cannot_exceed_maximum(setup_manager):

    config, allocator, cache, manager = setup_manager

    with pytest.raises(ValueError):
        manager.create_sequence("A", initial_tokens=65)

    assert manager.active_sequence_ids == ()


def test_append_failure_does_not_change_sequence(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=16)

    original_blocks = manager.get_block_table("A").block_ids

    # The allocator has 19 free blocks, but A needs only one more.
    manager.append_tokens("A", 16)

    assert manager.get_sequence_length("A") == 32
    assert manager.get_block_table("A").block_ids != original_blocks


def test_negative_append_rejected(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A")

    with pytest.raises(ValueError):
        manager.append_tokens("A", -1)


def test_memory_statistics(setup_manager):

    config, allocator, cache, manager = setup_manager

    manager.create_sequence("A", initial_tokens=40)
    manager.create_sequence("B", initial_tokens=20)

    stats = manager.get_stats()

    assert stats.total_blocks == 20
    assert stats.allocated_blocks == 5
    assert stats.free_blocks == 15

    assert stats.active_sequences == 2
    assert stats.total_tokens == 60

    assert stats.allocated_token_slots == 80
    assert stats.unused_token_slots == 20

    assert stats.utilization == pytest.approx(0.25)
    assert stats.token_utilization == pytest.approx(0.75)
    assert stats.internal_fragmentation == pytest.approx(0.25)


def test_empty_cache_statistics(setup_manager):

    config, allocator, cache, manager = setup_manager

    stats = manager.get_stats()

    assert stats.allocated_blocks == 0
    assert stats.total_tokens == 0
    assert stats.utilization == 0.0
    assert stats.token_utilization == 0.0
    assert stats.internal_fragmentation == 0.0


def test_create_sequence_allocation_failure_is_atomic(setup_manager):

    config, allocator, cache, manager = setup_manager

    # Occupy all 20 physical blocks with another sequence.
    manager.create_sequence("A", initial_tokens=64)
    manager.create_sequence("B", initial_tokens=64)
    manager.create_sequence("C", initial_tokens=64)
    manager.create_sequence("D", initial_tokens=64)

    assert allocator.allocated_count == 16

    # Four blocks remain, but this sequence needs five.
    with pytest.raises(MemoryError):
        manager.create_sequence("E", initial_tokens=65)

    assert manager.active_sequence_ids == ("A", "B", "C", "D")
    assert allocator.allocated_count == 16


def test_constructor_rejects_mismatched_allocator():

    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        dtype_bytes=2,
        max_batch_size=4,
        max_sequence_length=64,
    )

    allocator_a = BlockAllocator(20, 16)
    allocator_b = BlockAllocator(20, 16)

    cache = PagedKVCache(
        config,
        allocator_a,
        device="cpu",
        dtype=torch.float16,
    )

    with pytest.raises(ValueError):
        PagedCacheManager(config, allocator_b, cache)
