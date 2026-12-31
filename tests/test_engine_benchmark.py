
import pytest
import torch

from src.benchmarks.engine_benchmark import (
    InferenceEngineBenchmarkRunner,
)


class FakeModel:
    def parameters(self):
        yield torch.nn.Parameter(torch.zeros(1))


class FakeEngine:
    def __init__(self):
        self.model = FakeModel()
        self.received_inputs = None
        self.received_max_new_tokens = None

    def generate(self, inputs, max_new_tokens=128):
        self.received_inputs = inputs
        self.received_max_new_tokens = max_new_tokens

        return torch.tensor([[5, 6, 7]], device=inputs["input_ids"].device)


def make_runner():
    engine = FakeEngine()
    return InferenceEngineBenchmarkRunner(engine, device="cpu"), engine


def test_runner_records_generated_tokens_and_latency():
    runner, _ = make_runner()

    result = runner.run_once(
        {"input_ids": torch.tensor([[1, 2, 3]])},
        max_new_tokens=10,
    )

    assert result.prompt_tokens == 3
    assert result.generated_tokens == 3
    assert result.generated_token_ids == (5, 6, 7)
    assert result.total_latency_seconds > 0
    assert result.throughput_tokens_per_second > 0


def test_runner_passes_inputs_and_generation_limit():
    runner, engine = make_runner()
    inputs = {"input_ids": torch.tensor([[1, 2, 3]])}

    runner.run_once(inputs, max_new_tokens=20)

    assert engine.received_max_new_tokens == 20
    assert engine.received_inputs["input_ids"].shape == (1, 3)
    assert torch.equal(
        engine.received_inputs["attention_mask"],
        torch.ones((1, 3), dtype=torch.long),
    )


def test_runner_preserves_supplied_attention_mask():
    runner, engine = make_runner()

    mask = torch.tensor([[1, 1, 0]])
    runner.run_once(
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": mask,
        },
        max_new_tokens=10,
    )

    assert torch.equal(engine.received_inputs["attention_mask"], mask)


@pytest.mark.parametrize("max_new_tokens", [0, -1, True, 1.5])
def test_runner_rejects_invalid_generation_limit(max_new_tokens):
    runner, _ = make_runner()

    with pytest.raises(ValueError):
        runner.run_once(
            {"input_ids": torch.tensor([[1, 2, 3]])},
            max_new_tokens=max_new_tokens,
        )


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"input_ids": torch.tensor([1, 2, 3])},
        {"input_ids": torch.empty((1, 0), dtype=torch.long)},
        {"input_ids": torch.ones((2, 3), dtype=torch.long)},
        {
            "input_ids": torch.ones((1, 3), dtype=torch.long),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        },
    ],
)
def test_runner_rejects_invalid_inputs(inputs):
    runner, _ = make_runner()

    with pytest.raises(ValueError):
        runner.run_once(inputs, max_new_tokens=10)


def test_runner_rejects_empty_generation():
    class EmptyEngine(FakeEngine):
        def generate(self, inputs, max_new_tokens=128):
            return torch.empty((1, 0), dtype=torch.long)

    runner = InferenceEngineBenchmarkRunner(EmptyEngine(), device="cpu")

    with pytest.raises(RuntimeError, match="generated no tokens"):
        runner.run_once(
            {"input_ids": torch.tensor([[1, 2, 3]])},
            max_new_tokens=10,
        )

from collections import UserDict


def test_runner_accepts_dictionary_like_inputs():
    runner, engine = make_runner()

    inputs = UserDict({
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    })

    result = runner.run_once(inputs, max_new_tokens=10)

    assert result.prompt_tokens == 3
    assert result.generated_tokens == 3
    assert engine.received_inputs["input_ids"].shape == (1, 3)