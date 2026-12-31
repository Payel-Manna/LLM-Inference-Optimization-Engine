
from src.memory.hf_cache_compat import Cache

from src.memory.static_kv_cache import StaticKVCache


class StaticCacheAdapter(Cache):
    """
    Adapts our preallocated StaticKVCache to the Hugging Face Cache API.

    Initial scope:
    - Batch size: 1
    - Full attention layers
    - Sequential prefill and decode
    - No beam search
    """

    def __init__(self, static_cache: StaticKVCache):
        # Initialize the Hugging Face Cache base class.
        super().__init__(layers=[])

        self.static_cache = static_cache
        self.num_layers = static_cache.config.num_layers
        self.max_sequence_length = (
            static_cache.config.max_sequence_length
        )

        # Each layer tracks how many tokens have been written.
        self.sequence_lengths = [0] * self.num_layers

    def update(
        self,
        key_states,
        value_states,
        layer_idx,
        *args,
        **kwargs,
    ):
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("Invalid cache layer index.")

        if key_states.shape != value_states.shape:
            raise ValueError(
                "Key and value tensors must have identical shapes."
            )

        if key_states.ndim != 4:
            raise ValueError(
                "Expected KV tensors with shape "
                "[batch, kv_heads, sequence, head_dim]."
            )

        start_pos = self.sequence_lengths[layer_idx]
        num_tokens = key_states.shape[2]
        end_pos = start_pos + num_tokens

        if end_pos > self.max_sequence_length:
            raise MemoryError("Static KV cache capacity exceeded.")

        # Write new KV states into preallocated storage.
        self.static_cache.write(
            layer_idx=layer_idx,
            batch_slot=0,
            start_pos=start_pos,
            key=key_states,
            value=value_states,
        )

        # Advance this layer's sequence length.
        self.sequence_lengths[layer_idx] = end_pos

        # Attention requires the complete prefix, not just new tokens.
        return self.static_cache.read(
            layer_idx=layer_idx,
            batch_slot=0,
            start_pos=0,
            end_pos=end_pos,
        )

    def get_seq_length(self, layer_idx=0):
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("Invalid cache layer index.")

        return self.sequence_lengths[layer_idx]

    def get_mask_sizes(self, query_length, layer_idx):
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("Invalid cache layer index.")

        current_length = self.sequence_lengths[layer_idx]

        # The attention mask must cover the existing prefix
        # plus the tokens being processed in this forward pass.
        return current_length + query_length, 0

    def reset(self):
        # Keep the allocated GPU tensors; reset only bookkeeping.
        self.sequence_lengths = [0] * self.num_layers

    def crop(self, tokens_to_remove: int) -> None:
        current_length = self.get_seq_length()

        if tokens_to_remove < 0:
           target_length = current_length - tokens_to_remove
        else:
           target_length = max(0, current_length - tokens_to_remove)

        # Never expose KV positions that have not been written.
        target_length = min(current_length, target_length)

        for layer_idx in range(self.num_layers):
            self.sequence_lengths[layer_idx] = min(
               self.sequence_lengths[layer_idx],
               target_length
        )
        
    def reorder_cache(self, beam_idx):
        # This implementation currently supports batch size 1.
        if beam_idx.numel() != 1 or beam_idx.item() != 0:
            raise NotImplementedError(
                "Beam reordering is not supported by this adapter."
            )
