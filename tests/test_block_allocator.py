
import pytest

from src.memory.block_allocator import BlockAllocator


def test_initial_allocator_state():

    allocator = BlockAllocator(
        num_blocks=10,
        block_size=16
    )

    assert allocator.free_count == 10
    assert allocator.allocated_count == 0
    assert allocator.utilization == 0.0


def test_allocate_single_block():

    allocator = BlockAllocator(10, 16)

    block_id = allocator.allocate()

    assert block_id in allocator.allocated_blocks
    assert allocator.free_count == 9
    assert allocator.allocated_count == 1


def test_allocate_all_blocks():

    allocator = BlockAllocator(3, 16)

    allocated = allocator.allocate_many(3)

    assert len(allocated) == 3
    assert len(set(allocated)) == 3
    assert allocator.free_count == 0
    assert allocator.allocated_count == 3


def test_out_of_memory():

    allocator = BlockAllocator(2, 16)

    allocator.allocate()
    allocator.allocate()

    with pytest.raises(MemoryError):
        allocator.allocate()


def test_allocate_many_is_atomic():

    allocator = BlockAllocator(3, 16)

    allocator.allocate()

    with pytest.raises(MemoryError):
        allocator.allocate_many(3)

    assert allocator.allocated_count == 1
    assert allocator.free_count == 2


def test_free_block():

    allocator = BlockAllocator(5, 16)

    block_id = allocator.allocate()

    allocator.free(block_id)

    assert allocator.free_count == 5
    assert allocator.allocated_count == 0


def test_double_free():

    allocator = BlockAllocator(5, 16)

    block_id = allocator.allocate()

    allocator.free(block_id)

    with pytest.raises(ValueError):
        allocator.free(block_id)


def test_invalid_block_id():

    allocator = BlockAllocator(5, 16)

    with pytest.raises(ValueError):
        allocator.free(10)


def test_free_many():

    allocator = BlockAllocator(5, 16)

    blocks = allocator.allocate_many(3)

    allocator.free_many(blocks)

    assert allocator.free_count == 5
    assert allocator.allocated_count == 0


def test_free_many_is_atomic():

    allocator = BlockAllocator(5, 16)

    blocks = allocator.allocate_many(2)

    with pytest.raises(ValueError):
        allocator.free_many([blocks[0], 10])

    assert allocator.allocated_count == 2
    assert allocator.free_count == 3


def test_duplicate_free_many():

    allocator = BlockAllocator(5, 16)

    block_id = allocator.allocate()

    with pytest.raises(ValueError):
        allocator.free_many([block_id, block_id])


def test_reset():

    allocator = BlockAllocator(5, 16)

    allocator.allocate_many(3)

    allocator.reset()

    assert allocator.free_count == 5
    assert allocator.allocated_count == 0
    assert allocator.utilization == 0.0


def test_invalid_configuration():

    with pytest.raises(ValueError):
        BlockAllocator(0, 16)

    with pytest.raises(ValueError):
        BlockAllocator(10, 0)


def test_negative_allocation_count():

    allocator = BlockAllocator(5, 16)

    with pytest.raises(ValueError):
        allocator.allocate_many(-1)
