from src.memory.kv_cache_config import KVCacheConfig
from src.memory.memory_stats import MemoryStats


class KVCacheManager:

    def __init__(self, config: KVCacheConfig):
        self.config = config

        # sequence_id -> allocated token count
        self.sequences = {}

        self.allocated_tokens = 0

    def allocate(self, sequence_id: str, num_tokens: int):

        if not sequence_id:
            raise ValueError("sequence_id cannot be empty")

        if sequence_id in self.sequences:
            raise ValueError("Sequence already exists")

        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")

        if num_tokens > self.config.max_sequence_length:
            raise MemoryError("Sequence exceeds maximum length")

        if len(self.sequences) >= self.config.max_batch_size:
            raise MemoryError("Maximum batch capacity reached")

        if (
            self.allocated_tokens + num_tokens
            > self.config.max_batch_size
            * self.config.max_sequence_length
        ):
            raise MemoryError("KV cache capacity exceeded")

        self.sequences[sequence_id] = num_tokens
        self.allocated_tokens += num_tokens

    def append_tokens(self, sequence_id: str, num_tokens: int = 1):

        if sequence_id not in self.sequences:
            raise KeyError("Sequence does not exist")

        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")

        current_length = self.sequences[sequence_id]
        new_length = current_length + num_tokens

        if new_length > self.config.max_sequence_length:
            raise MemoryError("Maximum sequence length exceeded")

        self.sequences[sequence_id] = new_length
        self.allocated_tokens += num_tokens

    def release(self, sequence_id: str):

        if sequence_id not in self.sequences:
            raise KeyError("Sequence does not exist")

        released_tokens = self.sequences.pop(sequence_id)

        self.allocated_tokens -= released_tokens

    def get_sequence_length(self, sequence_id: str) -> int:

        if sequence_id not in self.sequences:
            raise KeyError("Sequence does not exist")

        return self.sequences[sequence_id]

    def get_stats(self) -> MemoryStats:

        used_bytes = (
            self.allocated_tokens
            * self.config.bytes_per_token
        )

        capacity_bytes = self.config.max_memory_bytes

        return MemoryStats(
            capacity_bytes=capacity_bytes,
            used_bytes=used_bytes,
            free_bytes=capacity_bytes - used_bytes,
            active_sequences=len(self.sequences),
            allocated_tokens=self.allocated_tokens
        )