
from src.memory.block_allocator import BlockAllocator


class BlockTable:
    """
    Maps logical sequence blocks to physical KV cache blocks.

    One BlockTable represents one sequence.

    The table does not store actual KV tensors.
    It only manages logical-to-physical block mapping.
    """

    def __init__(self, allocator: BlockAllocator):

        if not isinstance(allocator, BlockAllocator):
            raise TypeError("allocator must be a BlockAllocator.")

        self.allocator = allocator

        self._block_ids: list[int] = []
        self._token_count = 0

    def append_token(self) -> None:
        """Append one logical token to this sequence."""

        self.append_tokens(1)

    def append_tokens(self, count: int) -> None:
        """
        Increase sequence length by count tokens.

        Allocates additional physical blocks only when required.
        Allocation is atomic: failed allocation leaves the table
        and token count unchanged.
        """

        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError("count must be an integer.")

        if count < 0:
            raise ValueError("count cannot be negative.")

        if count == 0:
            return

        new_token_count = self._token_count + count

        required_blocks = (
            new_token_count + self.allocator.block_size - 1
        ) // self.allocator.block_size

        additional_blocks = required_blocks - len(self._block_ids)

        if additional_blocks > 0:
            new_block_ids = self.allocator.allocate_many(
                additional_blocks
            )

            self._block_ids.extend(new_block_ids)

        self._token_count = new_token_count

    def get_physical_block(self, logical_block_index: int) -> int:
        """Translate a logical block index into a physical block ID."""

        if not isinstance(logical_block_index, int) or isinstance(
            logical_block_index, bool
        ):
            raise TypeError("logical_block_index must be an integer.")

        if logical_block_index < 0:
            raise ValueError("Logical block index cannot be negative.")

        if logical_block_index >= len(self._block_ids):
            raise IndexError("Logical block does not exist.")

        return self._block_ids[logical_block_index]

    def get_physical_slot(self, token_position: int) -> tuple[int, int]:
        """
        Translate a logical token position into:

            (physical_block_id, offset_inside_block)
        """

        if not isinstance(token_position, int) or isinstance(
            token_position, bool
        ):
            raise TypeError("token_position must be an integer.")

        if token_position < 0:
            raise ValueError("Token position cannot be negative.")

        if token_position >= self._token_count:
            raise IndexError("Token position is outside the sequence.")

        logical_block_index = (
            token_position // self.allocator.block_size
        )

        offset = token_position % self.allocator.block_size

        physical_block_id = self._block_ids[logical_block_index]

        return physical_block_id, offset

    def truncate(self, new_token_count: int) -> None:
        """
        Shorten the sequence and release blocks no longer required.

        Blocks partially occupied by the remaining sequence are kept.
        """

        if not isinstance(new_token_count, int) or isinstance(
            new_token_count, bool
        ):
            raise TypeError("new_token_count must be an integer.")

        if new_token_count < 0:
            raise ValueError("Token count cannot be negative.")

        if new_token_count > self._token_count:
            raise ValueError(
                "truncate cannot increase sequence length."
            )

        required_blocks = (
            new_token_count + self.allocator.block_size - 1
        ) // self.allocator.block_size

        blocks_to_free = self._block_ids[required_blocks:]

        if blocks_to_free:
            self.allocator.free_many(blocks_to_free)

        self._block_ids = self._block_ids[:required_blocks]
        self._token_count = new_token_count

    def release(self) -> None:
        """Release all physical blocks owned by this sequence."""

        if self._block_ids:
            self.allocator.free_many(self._block_ids)

        self._block_ids.clear()
        self._token_count = 0

    @property
    def block_ids(self) -> tuple[int, ...]:
        return tuple(self._block_ids)

    @property
    def num_blocks(self) -> int:
        return len(self._block_ids)

    @property
    def token_count(self) -> int:
        return self._token_count

    @property
    def capacity_tokens(self) -> int:
        return self.num_blocks * self.allocator.block_size

    @property
    def unused_token_slots(self) -> int:
        return self.capacity_tokens - self.token_count

    @property
    def is_empty(self) -> bool:
        return self._token_count == 0
