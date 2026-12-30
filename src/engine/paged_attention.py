
import math

import torch

from src.memory.paged_kv_cache import PagedKVCache
from src.memory.block_table import BlockTable


def paged_attention_reference(
    query: torch.Tensor,
    cache: PagedKVCache,
    block_table: BlockTable,
    layer_idx: int,
) -> torch.Tensor:
    """
    Correctness-first single-token decode attention.

    Args:
        query:
            [1, num_query_heads, 1, head_dim]

        cache:
            Paged KV cache.

        block_table:
            Logical-to-physical block mapping for one sequence.

        layer_idx:
            Transformer layer index.

    Returns:
        Attention output:
            [1, num_query_heads, 1, head_dim]

    Note:
        This implementation gathers K/V into contiguous tensors.
        It is a reference implementation, not an optimized
        PagedAttention kernel.
    """

    if not isinstance(query, torch.Tensor):
        raise TypeError("query must be a torch.Tensor")

    if not isinstance(cache, PagedKVCache):
        raise TypeError("cache must be a PagedKVCache")

    if not isinstance(block_table, BlockTable):
        raise TypeError("block_table must be a BlockTable")

    if query.ndim != 4:
        raise ValueError("query must be a 4D tensor")

    if query.shape[0] != 1 or query.shape[2] != 1:
        raise ValueError("Only batch size 1 and one query token are supported")

    if query.shape[-1] != cache.head_dim:
        raise ValueError("query head dimension mismatch")

    if query.dtype != cache.dtype:
        raise ValueError("query dtype must match cache dtype")

    if query.device != cache.keys.device:
        raise ValueError("query and cache must be on the same device")

    num_query_heads = query.shape[1]
    num_kv_heads = cache.num_kv_heads

    if num_query_heads % num_kv_heads != 0:
        raise ValueError(
            "Number of query heads must be divisible by KV heads"
        )

    if block_table.token_count == 0:
        raise ValueError("Cannot perform attention on an empty sequence")

    # Reconstruct K/V in logical token order.
    keys, values = cache.gather_sequence(
        block_table=block_table,
        layer_idx=layer_idx,
    )

    # Grouped Query Attention:
    # Each KV head serves multiple query heads.
    groups = num_query_heads // num_kv_heads

    keys = keys.repeat_interleave(groups, dim=1)
    values = values.repeat_interleave(groups, dim=1)

    # Compute attention in FP32 for numerical stability.
    q = query.float()
    k = keys.float()
    v = values.float()

    scale = 1.0 / math.sqrt(cache.head_dim)

    # [1, num_query_heads, 1, sequence_length]
    scores = torch.matmul(
        q,
        k.transpose(-2, -1),
    ) * scale

    probabilities = torch.softmax(scores, dim=-1)

    # [1, num_query_heads, 1, head_dim]
    output = torch.matmul(probabilities, v)

    return output.to(dtype=query.dtype)
