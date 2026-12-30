
import math

import pytest
import torch

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.block_allocator import BlockAllocator
from src.memory.block_table import BlockTable
from src.memory.paged_kv_cache import PagedKVCache
from src.engine.paged_attention import paged_attention_reference


@pytest.fixture
def setup_attention():
    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        dtype_bytes=2,
        max_batch_size=4,
        max_sequence_length=64,
    )

    allocator = BlockAllocator(
        num_blocks=8,
        block_size=4,
    )

    cache = PagedKVCache(config, allocator)
    table = BlockTable(allocator)

    return cache, table


def test_paged_attention_matches_dense_reference(setup_attention):
    cache, table = setup_attention

    sequence_length = 6
    num_query_heads = 4

    table.append_tokens(sequence_length)

    torch.manual_seed(42)

    original_keys = []
    original_values = []

    for position in range(sequence_length):
        key = torch.randn(
            1, 2, 1, 4,
            dtype=cache.dtype,
        )

        value = torch.randn(
            1, 2, 1, 4,
            dtype=cache.dtype,
        )

        original_keys.append(key)
        original_values.append(value)

        cache.write_token(
            0,
            table,
            position,
            key,
            value,
        )

    query = torch.randn(
        1, num_query_heads, 1, 4,
        dtype=cache.dtype,
    )

    actual = paged_attention_reference(
        query,
        cache,
        table,
        layer_idx=0,
    )

    # Build an independent dense reference.
    dense_keys = torch.cat(original_keys, dim=2)
    dense_values = torch.cat(original_values, dim=2)

    groups = num_query_heads // cache.num_kv_heads

    dense_keys = dense_keys.repeat_interleave(groups, dim=1)
    dense_values = dense_values.repeat_interleave(groups, dim=1)

    q = query.float()
    k = dense_keys.float()
    v = dense_values.float()

    scores = torch.matmul(
        q,
        k.transpose(-2, -1),
    ) / math.sqrt(cache.head_dim)

    probabilities = torch.softmax(scores, dim=-1)

    expected = torch.matmul(probabilities, v).to(query.dtype)

    assert actual.shape == expected.shape

    assert torch.allclose(
        actual,
        expected,
        atol=1e-3,
        rtol=1e-3,
    )


def test_paged_attention_rejects_empty_sequence(setup_attention):
    cache, table = setup_attention

    query = torch.randn(
        1, 4, 1, 4,
        dtype=cache.dtype,
    )

    with pytest.raises(ValueError, match="empty sequence"):
        paged_attention_reference(query, cache, table, 0)


def test_paged_attention_rejects_invalid_query_shape(setup_attention):
    cache, table = setup_attention

    table.append_tokens(1)

    query = torch.randn(
        1, 4, 2, 4,
        dtype=cache.dtype,
    )

    with pytest.raises(ValueError):
        paged_attention_reference(query, cache, table, 0)


def test_paged_attention_rejects_incompatible_heads(setup_attention):
    cache, table = setup_attention

    table.append_tokens(1)

    query = torch.randn(
        1, 3, 1, 4,
        dtype=cache.dtype,
    )

    with pytest.raises(ValueError, match="divisible"):
        paged_attention_reference(query, cache, table, 0)


def test_paged_attention_rejects_invalid_layer(setup_attention):
    cache, table = setup_attention

    table.append_tokens(1)

    query = torch.randn(
        1, 4, 1, 4,
        dtype=cache.dtype,
    )

    with pytest.raises(ValueError):
        paged_attention_reference(query, cache, table, 2)
