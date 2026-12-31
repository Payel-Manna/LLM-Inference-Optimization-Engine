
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
        max_batch_size=1,
        max_sequence_length=64,
    )

    allocator = BlockAllocator(
        num_blocks=8,
        block_size=4,
    )

    cache = PagedKVCache(
        config=config,
        allocator=allocator,
        device="cpu",
        dtype=torch.float16,
    )

    table = BlockTable(allocator)

    return config, allocator, cache, table


def make_tensor(config, value):

    return torch.full(
        (
            1,
            config.num_kv_heads,
            1,
            config.head_dim,
        ),
        value,
        dtype=torch.float16,
    )


def test_tensor_shapes(setup_cache):

    config, allocator, cache, table = setup_cache

    expected_shape = (
        allocator.num_blocks,
        config.num_layers,
        config.num_kv_heads,
        allocator.block_size,
        config.head_dim,
    )

    assert cache.keys.shape == expected_shape
    assert cache.values.shape == expected_shape


def test_initial_memory_size(setup_cache):

    config, allocator, cache, table = setup_cache

    expected_bytes = (
        2
        * allocator.num_blocks
        * config.num_layers
        * config.num_kv_heads
        * allocator.block_size
        * config.head_dim
        * 2
    )

    assert cache.allocated_bytes == expected_bytes


def test_write_and_read_single_token(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()

    key = make_tensor(config, 1.5)
    value = make_tensor(config, 2.5)

    cache.write(
        layer_idx=0,
        physical_block_id=block_id,
        block_offset=0,
        key=key,
        value=value,
    )

    actual_key, actual_value = cache.read(0, block_id, 0)

    assert torch.equal(actual_key, key)
    assert torch.equal(actual_value, value)


def test_write_and_read_different_layers(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()

    key_0 = make_tensor(config, 1.0)
    value_0 = make_tensor(config, 2.0)

    key_1 = make_tensor(config, 3.0)
    value_1 = make_tensor(config, 4.0)

    cache.write(0, block_id, 0, key_0, value_0)
    cache.write(1, block_id, 0, key_1, value_1)

    actual_key_0, actual_value_0 = cache.read(0, block_id, 0)
    actual_key_1, actual_value_1 = cache.read(1, block_id, 0)

    assert torch.equal(actual_key_0, key_0)
    assert torch.equal(actual_value_0, value_0)

    assert torch.equal(actual_key_1, key_1)
    assert torch.equal(actual_value_1, value_1)


def test_different_offsets_are_independent(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()

    key_0 = make_tensor(config, 1.0)
    value_0 = make_tensor(config, 2.0)

    key_1 = make_tensor(config, 5.0)
    value_1 = make_tensor(config, 6.0)

    cache.write(0, block_id, 0, key_0, value_0)
    cache.write(0, block_id, 1, key_1, value_1)

    actual_key_0, actual_value_0 = cache.read(0, block_id, 0)
    actual_key_1, actual_value_1 = cache.read(0, block_id, 1)

    assert torch.equal(actual_key_0, key_0)
    assert torch.equal(actual_value_0, value_0)

    assert torch.equal(actual_key_1, key_1)
    assert torch.equal(actual_value_1, value_1)


def test_logical_token_write_and_read(setup_cache):

    config, allocator, cache, table = setup_cache

    table.append_tokens(8)

    key = make_tensor(config, 7.0)
    value = make_tensor(config, 9.0)

    cache.write_token(0, table, 5, key, value)

    actual_key, actual_value = cache.read_token(0, table, 5)

    assert torch.equal(actual_key, key)
    assert torch.equal(actual_value, value)


def test_logical_positions_cross_block_boundary(setup_cache):

    config, allocator, cache, table = setup_cache

    table.append_tokens(8)

    key_0 = make_tensor(config, 10.0)
    value_0 = make_tensor(config, 11.0)

    key_1 = make_tensor(config, 20.0)
    value_1 = make_tensor(config, 21.0)

    cache.write_token(0, table, 3, key_0, value_0)
    cache.write_token(0, table, 4, key_1, value_1)

    actual_key_0, actual_value_0 = cache.read_token(0, table, 3)
    actual_key_1, actual_value_1 = cache.read_token(0, table, 4)

    assert torch.equal(actual_key_0, key_0)
    assert torch.equal(actual_value_0, value_0)

    assert torch.equal(actual_key_1, key_1)
    assert torch.equal(actual_value_1, value_1)


def test_invalid_layer(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()

    key = make_tensor(config, 1.0)

    with pytest.raises(IndexError):
        cache.write(2, block_id, 0, key, key)


def test_invalid_block(setup_cache):

    config, allocator, cache, table = setup_cache

    key = make_tensor(config, 1.0)

    with pytest.raises(IndexError):
        cache.write(0, 100, 0, key, key)


def test_unallocated_block_rejected(setup_cache):

    config, allocator, cache, table = setup_cache

    key = make_tensor(config, 1.0)

    with pytest.raises(ValueError):
        cache.write(0, 0, 0, key, key)


def test_invalid_offset(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()
    key = make_tensor(config, 1.0)

    with pytest.raises(IndexError):
        cache.write(0, block_id, 4, key, key)


def test_wrong_tensor_shape(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()

    wrong_key = torch.zeros(
        (1, 2, 2, 4),
        dtype=torch.float16,
    )

    value = make_tensor(config, 1.0)

    with pytest.raises(ValueError):
        cache.write(0, block_id, 0, wrong_key, value)


def test_wrong_dtype(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()

    wrong_key = torch.zeros(
        (1, 2, 1, 4),
        dtype=torch.float32,
    )

    value = make_tensor(config, 1.0)

    with pytest.raises(ValueError):
        cache.write(0, block_id, 0, wrong_key, value)


def test_block_reuse_after_free(setup_cache):

    config, allocator, cache, table = setup_cache

    block_id = allocator.allocate()

    key = make_tensor(config, 5.0)
    value = make_tensor(config, 6.0)

    cache.write(0, block_id, 0, key, value)

    allocator.free(block_id)

    new_block_id = allocator.allocate()

    assert new_block_id == block_id

    new_key = make_tensor(config, 15.0)
    new_value = make_tensor(config, 16.0)

    cache.write(0, new_block_id, 0, new_key, new_value)

    actual_key, actual_value = cache.read(0, new_block_id, 0)

    assert torch.equal(actual_key, new_key)
    assert torch.equal(actual_value, new_value)


def test_wrong_allocator_block_table_rejected(setup_cache):

    config, allocator, cache, table = setup_cache

    other_allocator = BlockAllocator(8, 4)
    other_table = BlockTable(other_allocator)

    other_table.append_tokens(4)

    key = make_tensor(config, 1.0)

    with pytest.raises(ValueError):
        cache.write_token(0, other_table, 0, key, key)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for this device-normalization test",
)
def test_generic_cuda_device_is_normalized_and_accepts_cuda_tensors():

    config = KVCacheConfig(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        dtype_bytes=2,
        max_batch_size=1,
        max_sequence_length=64,
    )

    allocator = BlockAllocator(
        num_blocks=8,
        block_size=4,
    )

    cache = PagedKVCache(
        config=config,
        allocator=allocator,
        device="cuda",
        dtype=torch.float16,
    )

    expected_device = torch.device(
        "cuda", torch.cuda.current_device()
    )

    # Generic CUDA must resolve to the explicit active device.
    assert cache.device == expected_device
    assert cache.keys.device == expected_device
    assert cache.values.device == expected_device

    block_id = allocator.allocate()

    key = torch.full(
        (1, config.num_kv_heads, 1, config.head_dim),
        1.5,
        dtype=torch.float16,
        device="cuda",
    )

    value = torch.full(
        (1, config.num_kv_heads, 1, config.head_dim),
        2.5,
        dtype=torch.float16,
        device="cuda",
    )

    # This previously raised: ValueError: key device mismatch.
    cache.write(
        layer_idx=0,
        physical_block_id=block_id,
        block_offset=0,
        key=key,
        value=value,
    )

    actual_key, actual_value = cache.read(
        layer_idx=0,
        physical_block_id=block_id,
        block_offset=0,
    )

    assert torch.equal(actual_key, key)
    assert torch.equal(actual_value, value)
