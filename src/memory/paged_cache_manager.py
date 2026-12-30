
from dataclasses import dataclass

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.block_allocator import BlockAllocator
from src.memory.block_table import BlockTable
from src.memory.paged_kv_cache import PagedKVCache


@dataclass(frozen=True)
class PagedCacheStats:
    total_blocks: int
    free_blocks: int
    allocated_blocks: int

    active_sequences: int
    total_tokens: int

    allocated_token_slots: int
    unused_token_slots: int

    utilization: float
    token_utilization: float
    internal_fragmentation: float

    reserved_memory_bytes: int
    used_memory_bytes: int

    @property
    def reserved_memory_mib(self):
        return self.reserved_memory_bytes / (1024 ** 2)

    @property
    def used_memory_mib(self):
        return self.used_memory_bytes / (1024 ** 2)


class PagedCacheManager:
    """
    Coordinates multiple sequences using a shared paged KV cache.

    Responsibilities:
      - Create and track sequences.
      - Allocate blocks as sequences grow.
      - Translate logical token positions.
      - Read and write KV states.
      - Release sequence memory.
      - Track memory utilization and fragmentation.

    This manager assumes a single-process, single-threaded caller.
    It does not yet implement concurrent thread synchronization.
    """

    def __init__(
        self,
        config: KVCacheConfig,
        allocator: BlockAllocator,
        cache: PagedKVCache,
    ):

        if not isinstance(config, KVCacheConfig):
            raise TypeError("config must be a KVCacheConfig.")

        if not isinstance(allocator, BlockAllocator):
            raise TypeError("allocator must be a BlockAllocator.")

        if not isinstance(cache, PagedKVCache):
            raise TypeError("cache must be a PagedKVCache.")

        if cache.allocator is not allocator:
            raise ValueError(
                "Cache and manager must share the same allocator."
            )

        if cache.config != config:
            raise ValueError(
                "Cache and manager must use the same configuration."
            )

        if allocator.block_size > config.max_sequence_length:
            raise ValueError(
                "Block size cannot exceed maximum sequence length."
            )

        self.config = config
        self.allocator = allocator
        self.cache = cache

        # Sequence ID -> BlockTable
        self._sequences: dict[str, BlockTable] = {}

    def create_sequence(
        self,
        sequence_id: str,
        initial_tokens: int = 0,
    ) -> BlockTable:
        """
        Create a new sequence and optionally reserve its initial tokens.

        The sequence is registered only after initial allocation succeeds.
        """

        self._validate_sequence_id(sequence_id)
        self._validate_token_count(initial_tokens)

        if sequence_id in self._sequences:
            raise ValueError(
                f"Sequence {sequence_id!r} already exists."
            )

        if len(self._sequences) >= self.config.max_batch_size:
            raise MemoryError("Maximum active sequence count reached.")

        if initial_tokens > self.config.max_sequence_length:
            raise ValueError(
                "Initial tokens exceed maximum sequence length."
            )

        table = BlockTable(self.allocator)

        # BlockTable allocation is atomic.
        table.append_tokens(initial_tokens)

        self._sequences[sequence_id] = table

        return table

    def append_tokens(
        self,
        sequence_id: str,
        count: int = 1,
    ) -> None:
        """
        Append tokens to an existing sequence.

        Additional physical blocks are allocated only when required.
        """

        table = self._get_sequence(sequence_id)

        self._validate_token_count(count)

        new_length = table.token_count + count

        if new_length > self.config.max_sequence_length:
            raise ValueError(
                "Appending tokens would exceed maximum sequence length."
            )

        table.append_tokens(count)

    def write_token(
        self,
        sequence_id: str,
        layer_idx: int,
        token_position: int,
        key,
        value,
    ) -> None:
        """Write K/V states at a logical sequence position."""

        table = self._get_sequence(sequence_id)

        self.cache.write_token(
            layer_idx=layer_idx,
            block_table=table,
            token_position=token_position,
            key=key,
            value=value,
        )

    def read_token(
        self,
        sequence_id: str,
        layer_idx: int,
        token_position: int,
    ):
        """Read K/V states at a logical sequence position."""

        table = self._get_sequence(sequence_id)

        return self.cache.read_token(
            layer_idx=layer_idx,
            block_table=table,
            token_position=token_position,
        )

    def release_sequence(self, sequence_id: str) -> None:
        """
        Release all physical blocks belonging to a sequence.
        """

        table = self._get_sequence(sequence_id)

        table.release()

        del self._sequences[sequence_id]

    def get_sequence_length(self, sequence_id: str) -> int:
        return self._get_sequence(sequence_id).token_count

    def get_block_table(self, sequence_id: str) -> BlockTable:
        return self._get_sequence(sequence_id)

    def get_stats(self) -> PagedCacheStats:
        """Return current physical and logical memory statistics."""

        allocated_blocks = self.allocator.allocated_count
        free_blocks = self.allocator.free_count

        total_tokens = sum(
            table.token_count
            for table in self._sequences.values()
        )

        allocated_token_slots = (
            allocated_blocks * self.allocator.block_size
        )

        unused_token_slots = (
            allocated_token_slots - total_tokens
        )

        token_utilization = (
            total_tokens / allocated_token_slots
            if allocated_token_slots > 0
            else 0.0
        )

        internal_fragmentation = (
            unused_token_slots / allocated_token_slots
            if allocated_token_slots > 0
            else 0.0
        )

        bytes_per_block = (
            self.config.bytes_per_token
            * self.allocator.block_size
        )

        used_memory_bytes = (
            allocated_blocks * bytes_per_block
        )

        return PagedCacheStats(
            total_blocks=self.allocator.num_blocks,
            free_blocks=free_blocks,
            allocated_blocks=allocated_blocks,
            active_sequences=len(self._sequences),
            total_tokens=total_tokens,
            allocated_token_slots=allocated_token_slots,
            unused_token_slots=unused_token_slots,
            utilization=self.allocator.utilization,
            token_utilization=token_utilization,
            internal_fragmentation=internal_fragmentation,
            reserved_memory_bytes=self.cache.allocated_bytes,
            used_memory_bytes=used_memory_bytes,
        )

    def _get_sequence(self, sequence_id: str) -> BlockTable:

        self._validate_sequence_id(sequence_id)

        if sequence_id not in self._sequences:
            raise KeyError(
                f"Unknown sequence: {sequence_id!r}"
            )

        return self._sequences[sequence_id]

    @staticmethod
    def _validate_sequence_id(sequence_id):

        if not isinstance(sequence_id, str):
            raise TypeError("sequence_id must be a string.")

        if not sequence_id.strip():
            raise ValueError("sequence_id cannot be empty.")

    @staticmethod
    def _validate_token_count(count):

        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError("Token count must be an integer.")

        if count < 0:
            raise ValueError("Token count cannot be negative.")

    @property
    def active_sequence_ids(self) -> tuple[str, ...]:
        return tuple(self._sequences.keys())
