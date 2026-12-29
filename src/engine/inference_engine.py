
import torch

from src.engine.prefill import run_prefill
from src.engine.decode import decode_one_token


class InferenceEngine:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

        eos_ids = model.generation_config.eos_token_id

        if eos_ids is None:
            eos_ids = tokenizer.eos_token_id

        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]

        self.eos_token_ids = set(eos_ids)

    def generate(self, inputs, max_new_tokens=128):

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        if input_ids.shape[0] != 1:
            raise NotImplementedError(
                "This initial implementation supports batch size 1 only."
            )

        if input_ids.shape[1] == 0:
            raise ValueError("Input prompt cannot be empty.")

        if max_new_tokens == 0:
            return input_ids.new_empty((1, 0))

        generated_tokens = []

        with torch.inference_mode():

            # Stage 1: Prefill
            state = run_prefill(
                self.model,
                input_ids,
                attention_mask
            )

            next_logits = state.next_token_logits
            past_key_values = state.past_key_values
            attention_mask = state.attention_mask

            # Stage 2: Autoregressive decoding
            for _ in range(max_new_tokens):

                next_token = torch.argmax(
                    next_logits,
                    dim=-1,
                    keepdim=True
                )

                token_id = next_token.item()

                generated_tokens.append(next_token)

                # Stop if an EOS token is generated.
                if token_id in self.eos_token_ids:
                    break

                # Extend the attention mask for the new token.
                new_mask = torch.ones(
                    (1, 1),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device
                )

                attention_mask = torch.cat(
                    [attention_mask, new_mask],
                    dim=1
                )

                # Decode the newest token.
                next_logits, past_key_values = decode_one_token(
                    self.model,
                    next_token,
                    past_key_values,
                    attention_mask
                )

        return torch.cat(generated_tokens, dim=1)
