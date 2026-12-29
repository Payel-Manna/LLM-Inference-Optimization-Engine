import torch

from transformers import AutoModelForCausalLM

from src.config import EngineConfig


class ModelLoader:

    def __init__(self, config: EngineConfig):
        self.config = config

        self.model = None

    def load(self):

        device = self.config.resolved_device

        dtype = self.config.model_dtype

        print(f"Loading model: {self.config.model_id}")
        print(f"Device: {device}")
        print(f"Data type: {dtype}")

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False
        )

        self.model.to(device)

        self.model.eval()

        print("Model loaded successfully.")

        return self.model