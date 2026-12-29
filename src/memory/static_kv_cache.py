import torch

from src.memory.kv_cache_config import KVCacheConfig


class StaticKVCache:

    def __init__(
        self,
        config: KVCacheConfig,
        device="cpu",
        dtype=torch.float16
    ):
        self.config = config
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (
            config.num_layers,
            config.max_batch_size,
            config.num_kv_heads,
            config.max_sequence_length,
            config.head_dim
        )

        self.keys = torch.empty(
            shape,
            device=self.device,
            dtype=dtype
        )

        self.values = torch.empty(
            shape,
            device=self.device,
            dtype=dtype
        )

    def write(
        self,
        layer_idx: int,
        batch_slot: int,
        start_pos: int,
        key: torch.Tensor,
        value: torch.Tensor
    ):

        if not 0 <= layer_idx < self.config.num_layers:
            raise IndexError("Invalid layer index")

        if not 0 <= batch_slot < self.config.max_batch_size:
            raise IndexError("Invalid batch slot")

        if key.shape != value.shape:
            raise ValueError("Key and value shapes must match")

        if key.ndim != 4:
            raise ValueError("Expected [1, KV heads, tokens, head_dim]")

        if key.shape[0] != 1:
            raise ValueError("Only one sequence per write is supported")

        if key.shape[1] != self.config.num_kv_heads:
            raise ValueError("Invalid KV head count")

        if key.shape[3] != self.config.head_dim:
            raise ValueError("Invalid head dimension")

        if key.dtype != self.dtype or value.dtype != self.dtype:
            raise ValueError("Input dtype does not match cache dtype")

        if key.device != self.device or value.device != self.device:
            raise ValueError("Input device does not match cache device")

        num_tokens = key.shape[2]
        end_pos = start_pos + num_tokens

        if start_pos < 0 or end_pos > self.config.max_sequence_length:
            raise ValueError("Write exceeds cache capacity")

        self.keys[
            layer_idx,
            batch_slot,
            :,
            start_pos:end_pos,
            :
        ].copy_(key[0])

        self.values[
            layer_idx,
            batch_slot,
            :,
            start_pos:end_pos,
            :
        ].copy_(value[0])

    def read(
        self,
        layer_idx: int,
        batch_slot: int,
        start_pos: int,
        end_pos: int
    ):

        if not 0 <= layer_idx < self.config.num_layers:
            raise IndexError("Invalid layer index")

        if not 0 <= batch_slot < self.config.max_batch_size:
            raise IndexError("Invalid batch slot")

        if start_pos < 0 or end_pos < start_pos:
            raise ValueError("Invalid read range")

        if end_pos > self.config.max_sequence_length:
            raise ValueError("Read exceeds cache capacity")

        key = self.keys[
            layer_idx,
            batch_slot,
            :,
            start_pos:end_pos,
            :
        ].unsqueeze(0)

        value = self.values[
            layer_idx,
            batch_slot,
            :,
            start_pos:end_pos,
            :
        ].unsqueeze(0)

        return key, value

    @property
    def allocated_bytes(self):
        return (
            self.keys.numel() * self.keys.element_size()
            +
            self.values.numel() * self.values.element_size()
        )