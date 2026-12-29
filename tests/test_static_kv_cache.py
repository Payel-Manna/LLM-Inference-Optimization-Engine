import pytest
import torch

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.static_kv_cache import StaticKVCache


@pytest.fixture
def cache():
    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        dtype_bytes=2,
        max_batch_size=2,
        max_sequence_length=16
    )

    return StaticKVCache(config, device="cpu")


def test_preallocated_memory_size(cache):
    expected = 2 * 2 * 2 * 2 * 16 * 4 * 2
    assert cache.allocated_bytes == expected


def test_write_and_read(cache):
    key = torch.randn(1, 2, 3, 4, dtype=torch.float16)
    value = torch.randn(1, 2, 3, 4, dtype=torch.float16)

    cache.write(0, 0, 0, key, value)

    actual_key, actual_value = cache.read(0, 0, 0, 3)

    assert torch.equal(actual_key, key)
    assert torch.equal(actual_value, value)


def test_append_without_reallocation(cache):
    pointer_before = cache.keys.data_ptr()

    key = torch.randn(1, 2, 1, 4, dtype=torch.float16)
    value = torch.randn(1, 2, 1, 4, dtype=torch.float16)

    cache.write(0, 0, 0, key, value)
    cache.write(0, 0, 1, key, value)

    assert cache.keys.data_ptr() == pointer_before


def test_write_at_nonzero_position(cache):
    key = torch.ones(1, 2, 2, 4, dtype=torch.float16)
    value = torch.ones(1, 2, 2, 4, dtype=torch.float16)

    cache.write(0, 0, 5, key, value)

    actual_key, _ = cache.read(0, 0, 5, 7)

    assert torch.equal(actual_key, key)


def test_invalid_layer(cache):
    key = torch.ones(1, 2, 1, 4, dtype=torch.float16)

    with pytest.raises(IndexError):
        cache.write(10, 0, 0, key, key)


def test_capacity_overflow(cache):
    key = torch.ones(1, 2, 2, 4, dtype=torch.float16)

    with pytest.raises(ValueError):
        cache.write(0, 0, 15, key, key)


def test_invalid_dtype(cache):
    key = torch.ones(1, 2, 1, 4, dtype=torch.float32)

    with pytest.raises(ValueError):
        cache.write(0, 0, 0, key, key)