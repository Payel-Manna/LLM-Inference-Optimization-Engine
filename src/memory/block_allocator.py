
class BlockAllocator:
    """
    Manages a fixed pool of physical KV cache blocks.

    Each block stores KV data for block_size tokens.
    This class manages block IDs only; it does not allocate
    actual GPU tensors.
    """

    def __init__(self, num_blocks: int, block_size: int):

        if not isinstance(num_blocks, int) or isinstance(num_blocks, bool):
            raise TypeError("num_blocks must be an integer.")

        if not isinstance(block_size, int) or isinstance(block_size, bool):
            raise TypeError("block_size must be an integer.")

        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive.")

        if block_size <= 0:
            raise ValueError("block_size must be positive.")

        self.num_blocks = num_blocks
        self.block_size = block_size

        # Initially, every physical block is free.
        self._free_blocks = list(range(num_blocks))

        # Tracks currently allocated physical block IDs.
        self._allocated_blocks = set()

    def allocate(self) -> int:
        """
        Allocate one physical block.

        Returns:
            Physical block ID.

        Raises:
            MemoryError if no free block exists.
        """

        if not self._free_blocks:
            raise MemoryError("No free KV cache blocks available.")

        block_id = self._free_blocks.pop()

        self._allocated_blocks.add(block_id)

        return block_id

    def allocate_many(self, count: int) -> list[int]:
        """
        Atomically allocate multiple physical blocks.

        If insufficient capacity exists, nothing is allocated.
        """

        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError("count must be an integer.")

        if count < 0:
            raise ValueError("count cannot be negative.")

        if count > len(self._free_blocks):
            raise MemoryError(
                f"Requested {count} blocks, "
                f"but only {len(self._free_blocks)} are available."
            )

        return [self.allocate() for _ in range(count)]

    def free(self, block_id: int) -> None:
        """
        Return an allocated physical block to the free pool.
        """

        if not isinstance(block_id, int) or isinstance(block_id, bool):
            raise TypeError("block_id must be an integer.")

        if block_id < 0 or block_id >= self.num_blocks:
            raise ValueError("Invalid physical block ID.")

        if block_id not in self._allocated_blocks:
            raise ValueError(
                f"Block {block_id} is not currently allocated."
            )

        self._allocated_blocks.remove(block_id)

        self._free_blocks.append(block_id)

    def free_many(self, block_ids: list[int]) -> None:
        """
        Atomically free multiple physical blocks.
        """

        if not isinstance(block_ids, (list, tuple)):
            raise TypeError("block_ids must be a list or tuple.")

        if len(set(block_ids)) != len(block_ids):
            raise ValueError("Duplicate block IDs are not allowed.")

        # Validate everything before modifying allocator state.
        for block_id in block_ids:

            if not isinstance(block_id, int) or isinstance(block_id, bool):
                raise TypeError("Every block ID must be an integer.")

            if block_id < 0 or block_id >= self.num_blocks:
                raise ValueError(f"Invalid block ID: {block_id}")

            if block_id not in self._allocated_blocks:
                raise ValueError(
                    f"Block {block_id} is not currently allocated."
                )

        for block_id in block_ids:
            self.free(block_id)

    @property
    def free_count(self) -> int:
        return len(self._free_blocks)

    @property
    def allocated_count(self) -> int:
        return len(self._allocated_blocks)

    @property
    def free_blocks(self) -> tuple[int, ...]:
        return tuple(self._free_blocks)

    @property
    def allocated_blocks(self) -> frozenset[int]:
        return frozenset(self._allocated_blocks)

    @property
    def utilization(self) -> float:
        return self.allocated_count / self.num_blocks

    def reset(self) -> None:
        """
        Release all blocks and restore the initial pool.
        """

        self._free_blocks = list(range(self.num_blocks))
        self._allocated_blocks.clear()
