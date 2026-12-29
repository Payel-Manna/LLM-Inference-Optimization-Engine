from dataclasses import dataclass


@dataclass(frozen=True)
class KVCacheConfig:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int
    max_batch_size: int
    max_sequence_length: int

    def __post_init__(self):
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")

        if self.num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive")

        if self.head_dim <= 0:
            raise ValueError("head_dim must be positive")

        if self.dtype_bytes <= 0:
            raise ValueError("dtype_bytes must be positive")

        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")

        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")

    @property
    def bytes_per_token(self) -> int:
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * self.dtype_bytes
        )

    @property
    def max_memory_bytes(self) -> int:
        return (
            self.max_batch_size
            * self.max_sequence_length
            * self.bytes_per_token
        )