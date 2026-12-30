
import pytest
import torch

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.block_allocator import BlockAllocator
from src.memory.block_table import BlockTable
from src.memory.paged_kv_cache import PagedKVCache


@pytest.fixture
def setup_cache():
    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        dtype_bytes=2,
        max_batch_size=4,
        max_sequence_length=64,
    )

    allocator = BlockAllocator(num_blocks=8, block_size=4)
    cache = PagedKVCache(config, allocator)

    return config, allocator, cache


def test_gather_sequence_preserves_logical_order(setup_cache):
    _, allocator, cache = setup_cache

    table = BlockTable(allocator)
    table.append_tokens(6)

    for position in range(6):
        key = torch.full(
            (1, 2, 1, 4),
            float(position),
            dtype=cache.dtype,
            device=cache.keys.device,
        )

        value = torch.full(
            (1, 2, 1, 4),
            float(position + 100),
            dtype=cache.dtype,
            device=cache.values.device,
        )

        cache.write_token(0, table, position, key, value)

    keys, values = cache.gather_sequence(table, 0)

    assert keys.shape == (1, 2, 6, 4)
    assert values.shape == (1, 2, 6, 4)

    for position in range(6):
        expected_key = torch.full(
            (1, 2, 4),
            float(position),
            dtype=cache.dtype,
            device=cache.keys.device,
        )

        expected_value = torch.full(
            (1, 2, 4),
            float(position + 100),
            dtype=cache.dtype,
            device=cache.values.device,
        )

        assert torch.equal(keys[:, :, position, :], expected_key)
        assert torch.equal(values[:, :, position, :], expected_value)


def test_gather_empty_sequence(setup_cache):
    _, allocator, cache = setup_cache

    table = BlockTable(allocator)

    keys, values = cache.gather_sequence(table, 0)

    assert keys.shape == (1, 2, 0, 4)
    assert values.shape == (1, 2, 0, 4)

    assert keys.dtype == cache.dtype
    assert values.dtype == cache.dtype


def test_gather_invalid_layer(setup_cache):
    _, allocator, cache = setup_cache

    table = BlockTable(allocator)
    table.append_tokens(1)

    with pytest.raises(ValueError):
        cache.gather_sequence(table, 2)


def test_gather_rejects_different_allocator(setup_cache):
    config, _, cache = setup_cache

    different_allocator = BlockAllocator(
        num_blocks=8,
        block_size=4,
    )

    table = BlockTable(different_allocator)
    table.append_tokens(1)

    with pytest.raises(ValueError):
        cache.gather_sequence(table, 0)
