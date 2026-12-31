import pytest
import torch

from src.memory.block_allocator import BlockAllocator
from src.memory.block_table import BlockTable
from src.memory.kv_cache_config import KVCacheConfig
from src.memory.paged_kv_cache import PagedKVCache


def make_cache():
    config = KVCacheConfig(2, 1, 2, 4, 4, 16)
    allocator = BlockAllocator(8, 4)
    cache = PagedKVCache(config, allocator, device="cpu", dtype=torch.float32)
    return allocator, cache


def write_sequence(cache, table, layer, values):
    table.append_tokens(len(values))
    for position, value in enumerate(values):
        tensor = torch.full((1, 1, 1, 2), float(value))
        cache.write_token(layer, table, position, tensor, tensor + 1)


def test_gather_batch_preserves_order_and_left_pads_short_sequences():
    allocator, cache = make_cache()
    a, b, empty = BlockTable(allocator), BlockTable(allocator), BlockTable(allocator)
    write_sequence(cache, a, 0, [1, 2])
    write_sequence(cache, b, 0, [3, 4, 5])

    keys, values, lengths = cache.gather_batch([a, b, empty], 0)

    assert keys.shape == (3, 1, 3, 2)
    assert lengths.tolist() == [2, 3, 0]
    assert torch.equal(keys[0, :, 0, :], torch.zeros((1, 2)))
    assert torch.equal(keys[0, :, 1:, 0], torch.tensor([[1.0, 2.0]]))
    assert torch.equal(keys[1, :, :, 0], torch.tensor([[3.0, 4.0, 5.0]]))
    assert torch.equal(values[1], keys[1] + 1)
    assert torch.equal(keys[2], torch.zeros_like(keys[2]))


def test_gather_batch_supports_right_padding():
    allocator, cache = make_cache()
    a, b = BlockTable(allocator), BlockTable(allocator)
    write_sequence(cache, a, 0, [7])
    write_sequence(cache, b, 0, [8, 9, 10])

    keys, _, lengths = cache.gather_batch([a, b], 0, padding_side="right")

    assert lengths.tolist() == [1, 3]
    assert torch.equal(keys[0, :, 0, :], torch.tensor([[7.0, 7.0]]))
    assert torch.equal(keys[0, :, 1:, :], torch.zeros((1, 2, 2)))


def test_gather_batch_rejects_invalid_tables_and_padding_side():
    allocator, cache = make_cache()
    other_allocator = BlockAllocator(2, 4)
    other_table = BlockTable(other_allocator)

    with pytest.raises(ValueError, match="allocator"):
        cache.gather_batch([other_table], 0)
    with pytest.raises(ValueError, match="padding_side"):
        cache.gather_batch([], 0, padding_side="middle")
    with pytest.raises(TypeError, match="BlockTable"):
        cache.gather_batch([object()], 0)


def test_gather_batch_empty_input_returns_empty_batch():
    _, cache = make_cache()
    keys, values, lengths = cache.gather_batch([], 0)
    assert keys.shape == (0, 1, 0, 2)
    assert values.shape == (0, 1, 0, 2)
    assert lengths.shape == (0,)
