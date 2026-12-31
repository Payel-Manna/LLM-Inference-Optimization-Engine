
import torch

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.block_allocator import BlockAllocator
from src.memory.block_table import BlockTable


class PagedKVCache:
    """
    Fixed-size paged KV storage.

    Physical tensor layout:

        [num_blocks, num_layers, num_kv_heads, block_size, head_dim]

    The allocator manages physical block ownership.
    BlockTable maps logical token positions to physical blocks.
    PagedKVCache stores the actual K/V tensors.
    """

    def __init__(
        self,
        config: KVCacheConfig,
        allocator: BlockAllocator,
        device="cpu",
        dtype=torch.float16,
    ):

        if not isinstance(config, KVCacheConfig):
            raise TypeError("config must be a KVCacheConfig.")

        if not isinstance(allocator, BlockAllocator):
            raise TypeError("allocator must be a BlockAllocator.")

        if config.dtype_bytes != torch.empty(
            (), dtype=dtype
        ).element_size():
            raise ValueError("Configured dtype_bytes does not match dtype.")

        self.config = config
        self.allocator = allocator

        self.device = torch.device(device)

        # Resolve generic CUDA to the explicit active CUDA device.
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device(
                "cuda", torch.cuda.current_device()
            )
        self.dtype = dtype

        self.num_blocks = allocator.num_blocks
        self.block_size = allocator.block_size

        self.num_layers = config.num_layers
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim

        # One physical block stores all layers' K/V states.
        shape = (
            self.num_blocks,
            self.num_layers,
            self.num_kv_heads,
            self.block_size,
            self.head_dim,
        )

        self.keys = torch.empty(
            shape,
            device=self.device,
            dtype=self.dtype,
        )

        self.values = torch.empty(
            shape,
            device=self.device,
            dtype=self.dtype,
        )

    def _validate_layer(self, layer_idx):

        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool):
            raise TypeError("layer_idx must be an integer.")

        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("Invalid layer index.")

    def _validate_block(self, physical_block_id):

        if not isinstance(physical_block_id, int) or isinstance(
            physical_block_id, bool
        ):
            raise TypeError("physical_block_id must be an integer.")

        if not 0 <= physical_block_id < self.num_blocks:
            raise IndexError("Invalid physical block ID.")

        if physical_block_id not in self.allocator.allocated_blocks:
            raise ValueError("Physical block is not allocated.")

    def _validate_offset(self, block_offset):

        if not isinstance(block_offset, int) or isinstance(
            block_offset, bool
        ):
            raise TypeError("block_offset must be an integer.")

        if not 0 <= block_offset < self.block_size:
            raise IndexError("Invalid offset inside physical block.")

    def _validate_tensor(self, tensor, name):

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")

        expected_shape = (
            1,
            self.num_kv_heads,
            1,
            self.head_dim,
        )

        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, "
                f"got {tuple(tensor.shape)}."
            )

        if tensor.dtype != self.dtype:
            raise ValueError(f"{name} dtype mismatch.")

        if tensor.device != self.device:
            raise ValueError(f"{name} device mismatch.")

    def write(
        self,
        layer_idx: int,
        physical_block_id: int,
        block_offset: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """
        Write one token's K/V state into a physical block.

        Expected input shapes:

            [1, num_kv_heads, 1, head_dim]
        """

        self._validate_layer(layer_idx)
        self._validate_block(physical_block_id)
        self._validate_offset(block_offset)

        self._validate_tensor(key, "key")
        self._validate_tensor(value, "value")

        self.keys[
            physical_block_id,
            layer_idx,
            :,
            block_offset,
            :
        ].copy_(key[0, :, 0, :])

        self.values[
            physical_block_id,
            layer_idx,
            :,
            block_offset,
            :
        ].copy_(value[0, :, 0, :])

    def read(
        self,
        layer_idx: int,
        physical_block_id: int,
        block_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Read one token's K/V state.

        Returns:

            key:   [1, num_kv_heads, 1, head_dim]
            value: [1, num_kv_heads, 1, head_dim]
        """

        self._validate_layer(layer_idx)
        self._validate_block(physical_block_id)
        self._validate_offset(block_offset)

        key = self.keys[
            physical_block_id,
            layer_idx,
            :,
            block_offset,
            :
        ].unsqueeze(0).unsqueeze(2)

        value = self.values[
            physical_block_id,
            layer_idx,
            :,
            block_offset,
            :
        ].unsqueeze(0).unsqueeze(2)

        return key, value

    def write_token(
        self,
        layer_idx: int,
        block_table: BlockTable,
        token_position: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """
        Write a token using its logical sequence position.

        BlockTable performs logical-to-physical translation.
        """

        if not isinstance(block_table, BlockTable):
            raise TypeError("block_table must be a BlockTable.")

        if block_table.allocator is not self.allocator:
            raise ValueError(
                "BlockTable must use the same allocator as this cache."
            )

        physical_block_id, block_offset = (
            block_table.get_physical_slot(token_position)
        )

        self.write(
            layer_idx,
            physical_block_id,
            block_offset,
            key,
            value,
        )

    def read_token(
        self,
        layer_idx: int,
        block_table: BlockTable,
        token_position: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read a token using its logical sequence position."""

        if not isinstance(block_table, BlockTable):
            raise TypeError("block_table must be a BlockTable.")

        if block_table.allocator is not self.allocator:
            raise ValueError(
                "BlockTable must use the same allocator as this cache."
            )

        physical_block_id, block_offset = (
            block_table.get_physical_slot(token_position)
        )

        return self.read(
            layer_idx,
            physical_block_id,
            block_offset,
        )

    @property
    def allocated_bytes(self) -> int:
        """Total physical tensor storage, including currently free blocks."""

        return (
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
        )

    @property
    def allocated_mib(self) -> float:
        return self.allocated_bytes / (1024 ** 2)

    def gather_sequence(self, block_table, layer_idx: int):
        """
        Reconstruct a sequence's KV tensors in logical token order.

        Returns:
        keys:   [1, num_kv_heads, sequence_length, head_dim]
        values: [1, num_kv_heads, sequence_length, head_dim]
        """
        if not isinstance(block_table, BlockTable):
           raise TypeError("block_table must be a BlockTable")

        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool):
           raise TypeError("layer_idx must be an integer")

        if not 0 <= layer_idx < self.config.num_layers:
          raise ValueError("Invalid layer_idx")

        if block_table.allocator is not self.allocator:
          raise ValueError("BlockTable must use the same allocator")

        sequence_length = block_table.token_count

        if sequence_length == 0:
           shape = (1, self.config.num_kv_heads, 0, self.config.head_dim)
           return (
             torch.empty(shape, dtype=self.keys.dtype, device=self.keys.device),
             torch.empty(shape, dtype=self.values.dtype, device=self.values.device),
           )

        key_parts = []
        value_parts = []
 
        for position in range(sequence_length):
           physical_block, block_offset = block_table.get_physical_slot(position)

           key = self.keys[
            physical_block, layer_idx, :, block_offset, :
           ]
           value = self.values[
            physical_block, layer_idx, :, block_offset, :
           ]

           key_parts.append(key)
           value_parts.append(value)

        keys = torch.stack(key_parts, dim=1).unsqueeze(0)
        values = torch.stack(value_parts, dim=1).unsqueeze(0)

        return keys, values

    def gather_batch(
        self,
        block_tables: list[BlockTable] | tuple[BlockTable, ...],
        layer_idx: int,
        padding_side: str = "left",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather several logical sequences into a padded batch.

        Args:
            block_tables: One table per sequence, in batch order.
            layer_idx: Transformer layer to gather.
            padding_side: ``left`` or ``right``. Left padding is used by the
                continuous-batching engine so the final prompt position is
                aligned across rows.

        Returns:
            (keys, values, lengths), where K/V have shape
            ``[batch, kv_heads, max_length, head_dim]`` and lengths is a
            one-dimensional long tensor on the cache device. Padding is zero.
        """
        if not isinstance(block_tables, (list, tuple)):
            raise TypeError("block_tables must be a list or tuple.")
        if padding_side not in {"left", "right"}:
            raise ValueError("padding_side must be 'left' or 'right'.")
        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool):
            raise TypeError("layer_idx must be an integer.")
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError("Invalid layer_idx")

        for table in block_tables:
            if not isinstance(table, BlockTable):
                raise TypeError("Every item must be a BlockTable.")
            if table.allocator is not self.allocator:
                raise ValueError("All BlockTables must use this cache allocator.")

        lengths = torch.tensor(
            [table.token_count for table in block_tables],
            dtype=torch.long,
            device=self.device,
        )
        batch_size = len(block_tables)
        max_length = int(lengths.max().item()) if batch_size else 0
        shape = (batch_size, self.num_kv_heads, max_length, self.head_dim)
        keys = torch.zeros(shape, dtype=self.dtype, device=self.device)
        values = torch.zeros_like(keys)

        for row, table in enumerate(block_tables):
            if table.token_count == 0:
                continue
            row_keys, row_values = self.gather_sequence(table, layer_idx)
            start = max_length - table.token_count if padding_side == "left" else 0
            keys[row, :, start:start + table.token_count, :].copy_(row_keys[0])
            values[row, :, start:start + table.token_count, :].copy_(row_values[0])

        return keys, values, lengths
