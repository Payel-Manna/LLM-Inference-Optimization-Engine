from dataclasses import dataclass
import torch


@dataclass
class EngineConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"

    device: str = "auto"

    max_new_tokens: int = 128

    temperature: float = 0.0

    do_sample: bool = False

    @property
    def resolved_device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"

        return self.device

    @property
    def model_dtype(self):
        if self.resolved_device == "cuda":
            return torch.float16

        return torch.float32