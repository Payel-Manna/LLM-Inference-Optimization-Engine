
from __future__ import annotations

import torch
from src.memory.hf_cache_compat import Cache

from src.memory.paged_cache_manager import PagedCacheManager


class PagedCacheAdapter(Cache):
    """
    Hugging Face Cache adapter backed by PagedKVCache.

    Current scope:
    - Batch size 1
    - Sequential layer updates
    - Prefill and autoregressive decode
    - No beam search
    """

    def __init__(
        self,
        manager: PagedCacheManager,
        sequence_id: str,
    ):
        if not isinstance(manager, PagedCacheManager):
            raise TypeError("manager must be a PagedCacheManager")

        if sequence_id not in manager.active_sequence_ids:
            raise ValueError(
                f"Sequence {sequence_id!r} does not exist in the manager."
            )

        # The base Cache requires exactly one of these arguments.
        # Our storage is managed independently, so its layer list stays empty.
        super().__init__(layers=[])

        self.manager = manager
        self.sequence_id = sequence_id
        self.num_layers = manager.config.num_layers
        self.max_sequence_length = manager.config.max_sequence_length

        # Tracks the current model forward pass.
        self._write_start: int | None = None
        self._active_query_length: int | None = None
        self._next_layer_idx = 0

    def __len__(self) -> int:
        """Return the model's actual number of layers."""
        return self.num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the logical sequence length."""
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"Invalid layer index: {layer_idx}")

        return self.manager.get_sequence_length(self.sequence_id)

    def get_max_length(self, layer_idx: int | None = None) -> int:
        """Return the maximum supported sequence length."""
        if layer_idx is not None and not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"Invalid layer index: {layer_idx}")

        return self.max_sequence_length

    def get_max_cache_shape(self) -> int:
        """Compatibility method for Transformers versions that query it."""
        return self.max_sequence_length

    def get_mask_sizes(
        self,
        query_length: int,
        layer_idx: int,
    ) -> tuple[int, int]:
        """
        Return the key/value length and offset used to build the attention mask.

        This is called before the model updates the cache for the current
        forward pass, so the current query length must be added to the
        existing cached length.
        """
        if query_length < 0:
            raise ValueError("query_length must be non-negative")

        current_length = self.get_seq_length(layer_idx)
        return current_length + query_length, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Store this layer's K/V states and return the complete logical cache.

        Qwen applies rotary position embeddings before calling update().
        Therefore, the tensors stored here already contain RoPE-encoded keys.
        """
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"Invalid layer index: {layer_idx}")

        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError(
                "key_states and value_states must have shape "
                "[batch, kv_heads, query_length, head_dim]."
            )

        if key_states.shape != value_states.shape:
            raise ValueError("Key and value tensor shapes must match.")

        batch_size, num_kv_heads, query_length, head_dim = key_states.shape

        if batch_size != 1:
            raise NotImplementedError("Only batch size 1 is supported.")

        if num_kv_heads != self.manager.config.num_kv_heads:
            raise ValueError("Unexpected number of KV heads.")

        if head_dim != self.manager.config.head_dim:
            raise ValueError("Unexpected head dimension.")

        if query_length == 0:
            raise ValueError("query_length must be positive.")

        if key_states.dtype != self.manager.cache.keys.dtype:
            raise ValueError("Key tensor dtype does not match paged cache.")

        if value_states.dtype != self.manager.cache.values.dtype:
            raise ValueError("Value tensor dtype does not match paged cache.")

        if key_states.device != self.manager.cache.keys.device:
            raise ValueError("Key tensor device does not match paged cache.")

        if value_states.device != self.manager.cache.values.device:
            raise ValueError("Value tensor device does not match paged cache.")

        # Layer 0 starts a new model forward pass and reserves positions.
        if layer_idx == 0:
            if self._write_start is not None:
                raise RuntimeError(
                    "A previous cache update did not finish all layers."
                )

            old_length = self.manager.get_sequence_length(self.sequence_id)

            if old_length + query_length > self.max_sequence_length:
                raise ValueError("Maximum sequence length exceeded.")

            self.manager.append_tokens(
                self.sequence_id,
                query_length,
            )

            self._write_start = old_length
            self._active_query_length = query_length
            self._next_layer_idx = 0

        # Every layer must update exactly once and in model order.
        if layer_idx != self._next_layer_idx:
            raise RuntimeError(
                f"Expected layer {self._next_layer_idx}, "
                f"received layer {layer_idx}."
            )

        if query_length != self._active_query_length:
            raise RuntimeError(
                "Query length changed during a cache update."
            )

        assert self._write_start is not None

        # Write each new token into its logical position.
        for offset in range(query_length):
            token_position = self._write_start + offset

            self.manager.write_token(
                self.sequence_id,
                layer_idx,
                token_position,
                key_states[:, :, offset : offset + 1, :],
                value_states[:, :, offset : offset + 1, :],
            )

        # Gather blocks in logical token order for the attention implementation.
        block_table = self.manager.get_block_table(self.sequence_id)

        keys, values = self.manager.cache.gather_sequence(
            block_table,
            layer_idx,
        )

        self._next_layer_idx += 1

        # The final layer completes this model forward pass.
        if self._next_layer_idx == self.num_layers:
            self._write_start = None
            self._active_query_length = None
            self._next_layer_idx = 0

        return keys, values

    def reset(self) -> None:
        """Release the current sequence and recreate it empty."""
        if self._write_start is not None:
            raise RuntimeError("Cannot reset during an incomplete cache update.")

        self.manager.release_sequence(self.sequence_id)
        self.manager.create_sequence(self.sequence_id)

    def crop(self, tokens_to_remove: int) -> None:
        """
        Crop tokens from the end.

        Positive values remove that many tokens.
        Negative values crop to the absolute sequence length.
        """
        if self._write_start is not None:
            raise RuntimeError("Cannot crop during an incomplete cache update.")

        current_length = self.get_seq_length()

        if tokens_to_remove >= 0:
            new_length = max(0, current_length - tokens_to_remove)
        else:
            new_length = min(current_length, -tokens_to_remove)

        block_table = self.manager.get_block_table(self.sequence_id)
        block_table.truncate(new_length)

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reject beam reordering because this adapter supports batch size 1."""
        if beam_idx.numel() != 1 or beam_idx.item() != 0:
            raise NotImplementedError(
                "Beam reordering is not supported by PagedCacheAdapter."
            )

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats != 1:
            raise NotImplementedError(
                "Batch expansion is not supported by PagedCacheAdapter."
            )

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if indices.numel() != 1 or indices.item() != 0:
            raise NotImplementedError(
                "Batch selection is not supported by PagedCacheAdapter."
            )
