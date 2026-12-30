
import pytest

from src.memory.block_allocator import BlockAllocator
from src.memory.block_table import BlockTable


def create_table(num_blocks=20, block_size=16):
    allocator = BlockAllocator(num_blocks, block_size)
    table = BlockTable(allocator)
    return allocator, table


def test_initial_table():

    allocator, table = create_table()

    assert table.token_count == 0
    assert table.num_blocks == 0
    assert table.block_ids == ()
    assert table.is_empty


def test_append_first_token():

    allocator, table = create_table()

    table.append_token()

    assert table.token_count == 1
    assert table.num_blocks == 1
    assert allocator.allocated_count == 1


def test_append_within_existing_block():

    allocator, table = create_table()

    table.append_tokens(10)

    original_blocks = table.block_ids

    table.append_tokens(5)

    assert table.token_count == 15
    assert table.num_blocks == 1
    assert table.block_ids == original_blocks


def test_append_allocates_new_block_at_boundary():

    allocator, table = create_table()

    table.append_tokens(16)

    assert table.num_blocks == 1

    table.append_token()

    assert table.token_count == 17
    assert table.num_blocks == 2


def test_append_multiple_blocks():

    allocator, table = create_table()

    table.append_tokens(40)

    assert table.token_count == 40
    assert table.num_blocks == 3
    assert table.capacity_tokens == 48
    assert table.unused_token_slots == 8


def test_logical_to_physical_mapping():

    allocator, table = create_table()

    table.append_tokens(40)

    assert table.get_physical_block(0) == table.block_ids[0]
    assert table.get_physical_block(1) == table.block_ids[1]
    assert table.get_physical_block(2) == table.block_ids[2]


def test_physical_slot_mapping():

    allocator, table = create_table()

    table.append_tokens(40)

    physical_block, offset = table.get_physical_slot(35)

    assert physical_block == table.block_ids[2]
    assert offset == 3


def test_mapping_at_block_boundary():

    allocator, table = create_table()

    table.append_tokens(32)

    block_0, offset_0 = table.get_physical_slot(15)
    block_1, offset_1 = table.get_physical_slot(16)

    assert block_0 == table.block_ids[0]
    assert offset_0 == 15

    assert block_1 == table.block_ids[1]
    assert offset_1 == 0


def test_out_of_range_logical_block():

    allocator, table = create_table()

    table.append_tokens(16)

    with pytest.raises(IndexError):
        table.get_physical_block(1)


def test_out_of_range_token_position():

    allocator, table = create_table()

    table.append_tokens(10)

    with pytest.raises(IndexError):
        table.get_physical_slot(10)


def test_negative_token_position():

    allocator, table = create_table()

    table.append_tokens(10)

    with pytest.raises(ValueError):
        table.get_physical_slot(-1)


def test_append_allocation_failure_is_atomic():

    allocator, table = create_table(num_blocks=2)

    table.append_tokens(16)

    original_blocks = table.block_ids

    with pytest.raises(MemoryError):
        table.append_tokens(17)

    assert table.token_count == 16
    assert table.block_ids == original_blocks
    assert allocator.allocated_count == 1


def test_truncate_releases_unused_blocks():

    allocator, table = create_table()

    table.append_tokens(40)

    assert table.num_blocks == 3

    table.truncate(16)

    assert table.token_count == 16
    assert table.num_blocks == 1
    assert allocator.allocated_count == 1


def test_truncate_inside_existing_block():

    allocator, table = create_table()

    table.append_tokens(40)

    table.truncate(35)

    assert table.token_count == 35
    assert table.num_blocks == 3
    assert table.unused_token_slots == 13


def test_truncate_to_zero():

    allocator, table = create_table()

    table.append_tokens(40)

    table.truncate(0)

    assert table.is_empty
    assert table.num_blocks == 0
    assert allocator.allocated_count == 0


def test_truncate_cannot_increase_length():

    allocator, table = create_table()

    table.append_tokens(10)

    with pytest.raises(ValueError):
        table.truncate(20)


def test_release_all_blocks():

    allocator, table = create_table()

    table.append_tokens(40)

    table.release()

    assert table.is_empty
    assert table.num_blocks == 0
    assert allocator.free_count == 20
    assert allocator.allocated_count == 0


def test_release_is_idempotent():

    allocator, table = create_table()

    table.append_tokens(20)

    table.release()
    table.release()

    assert allocator.allocated_count == 0


def test_append_after_release():

    allocator, table = create_table()

    table.append_tokens(20)
    table.release()

    table.append_tokens(10)

    assert table.token_count == 10
    assert table.num_blocks == 1
    assert allocator.allocated_count == 1


def test_zero_append_does_nothing():

    allocator, table = create_table()

    table.append_tokens(0)

    assert table.token_count == 0
    assert table.num_blocks == 0


def test_negative_append():

    allocator, table = create_table()

    with pytest.raises(ValueError):
        table.append_tokens(-1)
