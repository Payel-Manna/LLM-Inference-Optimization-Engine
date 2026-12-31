from __future__ import annotations

import torch

from src.memory.hf_cache_compat import Cache
from src.memory.paged_cache_manager import PagedCacheManager


class BatchedPagedCacheAdapter(Cache):
    """Hugging Face Cache adapter for a batch of independent paged sequences.

    The adapter is scoped to one model forward pass and one ordered batch of
    sequence IDs. Paged storage remains owned by ``PagedCacheManager``.

    Prefill accepts left-padded input and compacts each row's valid suffix into
    its own logical sequence. Decode accepts one token per sequence. Returned
    K/V tensors are left-padded to the longest sequence in this batch.

    The implementation is correctness-first: it gathers each sequence into a
    dense batch tensor for the model's attention implementation. It is not a
    fused PagedAttention kernel.
    """

    def __init__(
        self,
        manager: PagedCacheManager,
        sequence_ids: tuple[str, ...] | list[str],
        prompt_lengths: tuple[int, ...] | list[int] | None = None,
    ):
        if not isinstance(manager, PagedCacheManager):
            raise TypeError("manager must be a PagedCacheManager")

        sequence_ids = tuple(sequence_ids)
        if not sequence_ids:
            raise ValueError("At least one sequence ID is required.")
        if len(set(sequence_ids)) != len(sequence_ids):
            raise ValueError("sequence_ids must be unique.")
        for sequence_id in sequence_ids:
            if sequence_id not in manager.active_sequence_ids:
                raise ValueError(f"Unknown sequence: {sequence_id!r}.")

        if prompt_lengths is not None:
            prompt_lengths = tuple(prompt_lengths)
            if len(prompt_lengths) != len(sequence_ids):
                raise ValueError("prompt_lengths must match sequence_ids.")
            if any(
                not isinstance(length, int)
                or isinstance(length, bool)
                or length <= 0
                for length in prompt_lengths
            ):
                raise ValueError("Every prompt length must be a positive integer.")

        super().__init__(layers=[])
        self.manager = manager
        self.sequence_ids = sequence_ids
        self.prompt_lengths = prompt_lengths
        self.num_layers = manager.config.num_layers
        self.max_sequence_length = manager.config.max_sequence_length

        self._old_lengths: tuple[int, ...] | None = None
        self._write_starts: tuple[int, ...] | None = None
        self._active_query_length: int | None = None
        self._next_layer_idx = 0
        self._transaction_active = False

    def __len__(self) -> int:
        return self.num_layers

    @property
    def batch_size(self) -> int:
        return len(self.sequence_ids)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        self._validate_layer(layer_idx)
        return max(
            self.manager.get_sequence_length(sequence_id)
            for sequence_id in self.sequence_ids
        )

    def get_max_length(self, layer_idx: int | None = None) -> int:
        if layer_idx is not None:
            self._validate_layer(layer_idx)
        return self.max_sequence_length

    def get_max_cache_shape(self) -> int:
        return self.max_sequence_length

    def get_mask_sizes(
        self,
        query_length: int,
        layer_idx: int,
    ) -> tuple[int, int]:
        if not isinstance(query_length, int) or isinstance(query_length, bool):
            raise TypeError("query_length must be an integer.")
        if query_length < 0:
            raise ValueError("query_length must be non-negative")
        self._validate_layer(layer_idx)
        return self.get_seq_length(layer_idx) + query_length, 0

    def _validate_layer(self, layer_idx: int) -> None:
        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool):
            raise TypeError("layer_idx must be an integer.")
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"Invalid layer index: {layer_idx}")

    def _validate_states(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> int:
        self._validate_layer(layer_idx)
        if not isinstance(key_states, torch.Tensor) or not isinstance(value_states, torch.Tensor):
            raise TypeError("key_states and value_states must be tensors.")
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError("K/V tensors must have shape [batch, heads, query, dim].")
        if key_states.shape != value_states.shape:
            raise ValueError("Key and value tensor shapes must match.")
        batch, heads, query_length, head_dim = key_states.shape
        if batch != self.batch_size:
            raise ValueError(f"Expected batch size {self.batch_size}, got {batch}.")
        if heads != self.manager.config.num_kv_heads:
            raise ValueError("Unexpected number of KV heads.")
        if head_dim != self.manager.config.head_dim:
            raise ValueError("Unexpected head dimension.")
        cache = self.manager.cache
        if key_states.dtype != cache.keys.dtype or value_states.dtype != cache.values.dtype:
            raise ValueError("K/V dtype does not match paged cache.")
        if key_states.device != cache.keys.device or value_states.device != cache.values.device:
            raise ValueError("K/V device does not match paged cache.")
        if query_length <= 0:
            raise ValueError("query_length must be positive.")
        return query_length

    def _begin_update(self, query_length: int) -> None:
        if self._transaction_active:
            raise RuntimeError("A previous batched cache update is incomplete.")

        old_lengths = tuple(
            self.manager.get_sequence_length(sequence_id)
            for sequence_id in self.sequence_ids
        )
        if self.prompt_lengths is not None:
            additions = self.prompt_lengths
            if query_length != max(additions):
                raise ValueError("Prefill query length must equal the longest prompt.")
            if any(old != 0 for old in old_lengths):
                raise ValueError("Prefill sequences must have empty caches.")
        else:
            if query_length != 1:
                raise ValueError("Decode updates must contain exactly one token per sequence.")
            additions = (1,) * self.batch_size

        for old, addition in zip(old_lengths, additions):
            if old + addition > self.max_sequence_length:
                raise ValueError("Maximum sequence length exceeded.")

        try:
            for sequence_id, addition in zip(self.sequence_ids, additions):
                self.manager.append_tokens(sequence_id, addition)
        except Exception:
            for sequence_id, old_length in zip(self.sequence_ids, old_lengths):
                table = self.manager.get_block_table(sequence_id)
                table.truncate(old_length)
            raise

        self._old_lengths = old_lengths
        self._write_starts = old_lengths
        self._active_query_length = query_length
        self._next_layer_idx = 0
        self._transaction_active = True

    def _rollback(self) -> None:
        if self._old_lengths is not None:
            for sequence_id, old_length in zip(self.sequence_ids, self._old_lengths):
                if sequence_id in self.manager.active_sequence_ids:
                    self.manager.get_block_table(sequence_id).truncate(old_length)
        self._clear_transaction()

    def _clear_transaction(self) -> None:
        self._old_lengths = None
        self._write_starts = None
        self._active_query_length = None
        self._next_layer_idx = 0
        self._transaction_active = False

    def abort_update(self) -> None:
        """Roll back logical lengths if model execution fails mid-forward."""
        self._rollback()

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_length = self._validate_states(key_states, value_states, layer_idx)

        if layer_idx == 0:
            self._begin_update(query_length)
        elif not self._transaction_active:
            raise RuntimeError("Layer 0 must begin each batched cache update.")

        if layer_idx != self._next_layer_idx:
            raise RuntimeError(
                f"Expected layer {self._next_layer_idx}, received layer {layer_idx}."
            )
        if query_length != self._active_query_length:
            raise RuntimeError("Query length changed between transformer layers.")

        assert self._old_lengths is not None
        assert self._write_starts is not None

        try:
            for row, (sequence_id, old_length) in enumerate(
                zip(self.sequence_ids, self._write_starts)
            ):
                if self.prompt_lengths is None:
                    valid_start = 0
                    valid_length = 1
                else:
                    valid_length = self.prompt_lengths[row]
                    valid_start = query_length - valid_length

                for offset in range(valid_length):
                    source_position = valid_start + offset
                    self.manager.write_token(
                        sequence_id,
                        layer_idx,
                        old_length + offset,
                        key_states[row:row + 1, :, source_position:source_position + 1, :],
                        value_states[row:row + 1, :, source_position:source_position + 1, :],
                    )

            tables = [
                self.manager.get_block_table(sequence_id)
                for sequence_id in self.sequence_ids
            ]
            keys, values, _ = self.manager.cache.gather_batch(
                tables,
                layer_idx,
                padding_side="left",
            )

            self._next_layer_idx += 1
            if self._next_layer_idx == self.num_layers:
                self._clear_transaction()
            return keys, values
        except Exception:
            self._rollback()
            raise

    def reset(self) -> None:
        if self._transaction_active:
            raise RuntimeError("Cannot reset during an incomplete cache update.")
        for sequence_id in self.sequence_ids:
            if sequence_id in self.manager.active_sequence_ids:
                self.manager.release_sequence(sequence_id)
                self.manager.create_sequence(sequence_id)

    def crop(self, max_length: int) -> None:
        if self._transaction_active:
            raise RuntimeError("Cannot crop during an incomplete cache update.")
        if not isinstance(max_length, int) or isinstance(max_length, bool):
            raise TypeError("max_length must be an integer.")
        if max_length < 0:
            raise ValueError("max_length cannot be negative.")
        for sequence_id in self.sequence_ids:
            table = self.manager.get_block_table(sequence_id)
            table.truncate(min(table.token_count, max_length))

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        expected = torch.arange(self.batch_size, device=beam_idx.device)
        if beam_idx.numel() != self.batch_size or not torch.equal(beam_idx, expected):
            raise NotImplementedError("Beam reordering is not supported.")

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats != 1:
            raise NotImplementedError("Batch expansion is not supported.")

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        expected = torch.arange(self.batch_size, device=indices.device)
        if indices.numel() != self.batch_size or not torch.equal(indices, expected):
            raise NotImplementedError("Batch selection/reordering is not supported.")
