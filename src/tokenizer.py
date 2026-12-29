from transformers import AutoTokenizer


class Tokenizer:

    def __init__(self, model_id: str):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=False
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def encode(self, text: str):
        return self.tokenizer(
            text,
            return_tensors="pt"
        )

    def decode(self, token_ids):
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True
        )

    def get_vocab_size(self):
        return self.tokenizer.vocab_size