
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class PrefillState:
    next_token_logits: torch.Tensor
    past_key_values: Any
    attention_mask: torch.Tensor


def run_prefill(model, input_ids, attention_mask):
    """
    Process the complete prompt and initialize the KV cache.
    """

    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True
        )

    if outputs.past_key_values is None:
        raise RuntimeError("Model did not return a KV cache.")

    return PrefillState(
        next_token_logits=outputs.logits[:, -1, :],
        past_key_values=outputs.past_key_values,
        attention_mask=attention_mask
    )
