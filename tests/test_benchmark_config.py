import pytest

from src.benchmarks.config import BenchmarkConfig
from src.benchmarks.workloads import (
    BenchmarkPrompt,
    DEFAULT_PROMPTS,
)


def test_default_benchmark_config():
    config = BenchmarkConfig()

    assert config.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.max_new_tokens == 100
    assert config.warmup_runs == 1
    assert config.repetitions == 5
    assert config.device == "auto"
    assert config.verify_outputs is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": 0},
        {"max_new_tokens": -1},
        {"max_new_tokens": True},
        {"warmup_runs": -1},
        {"warmup_runs": True},
        {"repetitions": 0},
        {"repetitions": -1},
        {"repetitions": True},
        {"device": "tpu"},
        {"model_id": ""},
    ],
)
def test_invalid_benchmark_config(kwargs):
    with pytest.raises(ValueError):
        BenchmarkConfig(**kwargs)


def test_zero_warmup_runs_is_valid():
    config = BenchmarkConfig(warmup_runs=0)

    assert config.warmup_runs == 0


def test_benchmark_prompts_are_non_empty():
    assert len(DEFAULT_PROMPTS) == 3

    for prompt in DEFAULT_PROMPTS:
        assert isinstance(prompt, BenchmarkPrompt)
        assert prompt.name
        assert prompt.text


def test_invalid_prompt_is_rejected():
    with pytest.raises(ValueError):
        BenchmarkPrompt(name="", text="Valid prompt")

    with pytest.raises(ValueError):
        BenchmarkPrompt(name="valid", text=" ")
