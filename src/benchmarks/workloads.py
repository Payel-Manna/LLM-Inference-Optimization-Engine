from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkPrompt:
    """A named, reproducible inference prompt."""

    name: str
    text: str

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("Prompt name cannot be empty.")

        if not self.text.strip():
            raise ValueError("Prompt text cannot be empty.")


DEFAULT_PROMPTS = (
    BenchmarkPrompt(
        name="kv_cache",
        text=(
            "Explain why key-value caching speeds up "
            "autoregressive language model inference."
        ),
    ),
    BenchmarkPrompt(
        name="continuous_batching",
        text=(
            "Explain continuous batching in large language "
            "model inference serving."
        ),
    ),
    BenchmarkPrompt(
        name="inference_architecture",
        text=(
            "Describe the difference between prefill and decode "
            "in transformer inference."
        ),
    ),
)
