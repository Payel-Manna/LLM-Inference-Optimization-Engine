
import pytest
import torch

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.static_kv_cache import StaticKVCache
from src.memory.static_cache_adapter import StaticCacheAdapter


@pytest.fixture
def adapter():
    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        dtype_bytes=2,
        max_batch_size=1,
        max_sequence_length=16,
    )

    storage = StaticKVCache(
        config=config,
        device="cpu",
        dtype=torch.float16,
    )

    return StaticCacheAdapter(storage)


def test_prefill_update(adapter):
    keys = torch.randn(1, 2, 5, 4, dtype=torch.float16)
    values = torch.randn_like(keys)

    returned_keys, returned_values = adapter.update(
        keys, values, layer_idx=0
    )

    assert returned_keys.shape == (1, 2, 5, 4)
    assert returned_values.shape == (1, 2, 5, 4)
    assert adapter.get_seq_length(0) == 5

    assert torch.equal(returned_keys, keys)
    assert torch.equal(returned_values, values)


def test_decode_appends_to_existing_prefix(adapter):
    keys1 = torch.randn(1, 2, 5, 4, dtype=torch.float16)
    values1 = torch.randn_like(keys1)

    adapter.update(keys1, values1, layer_idx=0)

    keys2 = torch.randn(1, 2, 1, 4, dtype=torch.float16)
    values2 = torch.randn_like(keys2)

    returned_keys, returned_values = adapter.update(
        keys2, values2, layer_idx=0
    )

    assert returned_keys.shape[2] == 6
    assert returned_values.shape[2] == 6

    assert torch.equal(returned_keys[:, :, :5, :], keys1)
    assert torch.equal(returned_keys[:, :, 5:, :], keys2)

    assert adapter.get_seq_length(0) == 6


def test_layers_track_lengths_independently(adapter):
    keys = torch.randn(1, 2, 5, 4, dtype=torch.float16)
    values = torch.randn_like(keys)

    adapter.update(keys, values, layer_idx=0)

    assert adapter.get_seq_length(0) == 5
    assert adapter.get_seq_length(1) == 0


def test_mask_sizes(adapter):
    keys = torch.randn(1, 2, 5, 4, dtype=torch.float16)
    values = torch.randn_like(keys)

    adapter.update(keys, values, layer_idx=0)

    assert adapter.get_mask_sizes(1, 0) == (6, 0)


def test_reset_preserves_storage(adapter):
    key_pointer = adapter.static_cache.keys.data_ptr()
    value_pointer = adapter.static_cache.values.data_ptr()

    keys = torch.randn(1, 2, 5, 4, dtype=torch.float16)
    values = torch.randn_like(keys)

    adapter.update(keys, values, layer_idx=0)
    adapter.reset()

    assert adapter.get_seq_length(0) == 0
    assert adapter.static_cache.keys.data_ptr() == key_pointer
    assert adapter.static_cache.values.data_ptr() == value_pointer


def test_capacity_overflow(adapter):
    keys = torch.randn(1, 2, 17, 4, dtype=torch.float16)
    values = torch.randn_like(keys)

    with pytest.raises(MemoryError):
        adapter.update(keys, values, layer_idx=0)


def test_invalid_layer(adapter):
    keys = torch.randn(1, 2, 1, 4, dtype=torch.float16)
    values = torch.randn_like(keys)

    with pytest.raises(IndexError):
        adapter.update(keys, values, layer_idx=2)

def test_crop_zero_does_not_change_length(adapter):
    adapter.sequence_lengths = [10] * adapter.num_layers

    adapter.crop(0)

    assert adapter.sequence_lengths == [10] * adapter.num_layers


def test_crop_removes_requested_tokens(adapter):
    adapter.sequence_lengths = [10] * adapter.num_layers

    adapter.crop(3)

    assert adapter.sequence_lengths == [7] * adapter.num_layers


def test_crop_negative_tokens_does_not_expose_unwritten_positions(adapter):
    adapter.sequence_lengths = [10] * adapter.num_layers

    adapter.crop(-2)

    assert adapter.sequence_lengths == [10] * adapter.num_layers