
import torch


def decode_one_token(
    model,
    token_ids,
    past_key_values,
    attention_mask
):
    """
    Process one new token using the existing KV cache.
    """

    with torch.inference_mode():
        outputs = model(
            input_ids=token_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True
        )

    return (
        outputs.logits[:, -1, :],
        outputs.past_key_values
    )
