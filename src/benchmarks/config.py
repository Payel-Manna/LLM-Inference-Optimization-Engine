from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration shared by all benchmark implementations."""

    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"

    max_new_tokens: int = 100

    warmup_runs: int = 1

    repetitions: int = 5

    device: str = "auto"

    verify_outputs: bool = True

    def __post_init__(self):
        if not self.model_id:
            raise ValueError("model_id cannot be empty.")

        if (
            not isinstance(self.max_new_tokens, int)
            or isinstance(self.max_new_tokens, bool)
            or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

        if (
            not isinstance(self.warmup_runs, int)
            or isinstance(self.warmup_runs, bool)
            or self.warmup_runs < 0
        ):
            raise ValueError("warmup_runs must be a non-negative integer.")

        if (
            not isinstance(self.repetitions, int)
            or isinstance(self.repetitions, bool)
            or self.repetitions <= 0
        ):
            raise ValueError("repetitions must be a positive integer.")

        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu, or cuda.")
