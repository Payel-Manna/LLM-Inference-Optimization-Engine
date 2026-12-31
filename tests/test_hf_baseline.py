import pytest
import torch

from src.benchmarks.hf_baseline import HuggingFaceBaselineRunner


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0


class FakeModel:
    def __init__(self):
        self.calls = []

    def parameters(self):
        yield torch.nn.Parameter(torch.zeros(1))

    def generate(self, **kwargs):
        self.calls.append(kwargs)

        input_ids = kwargs["input_ids"]

        generated = torch.tensor(
            [[5, 6, 7]],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )

        return torch.cat([input_ids, generated], dim=1)


def make_runner():
    model = FakeModel()
    tokenizer = FakeTokenizer()

    runner = HuggingFaceBaselineRunner(
        model=model,
        tokenizer=tokenizer,
        device="cpu",
    )

    return runner, model


def test_huggingface_runner_generates_tokens():
    runner, model = make_runner()

    inputs = {
        "input_ids": torch.tensor([[10, 11, 12]]),
        "attention_mask": torch.ones((1, 3), dtype=torch.long),
    }

    result = runner.run_once(inputs, max_new_tokens=10)

    assert result.prompt_tokens == 3
    assert result.generated_tokens == 3
    assert result.generated_token_ids == (5, 6, 7)
    assert result.total_latency_seconds > 0

    kwargs = model.calls[0]

    assert kwargs["do_sample"] is False
    assert kwargs["num_beams"] == 1
    assert kwargs["repetition_penalty"] == 1.0
    assert kwargs["use_cache"] is True


def test_huggingface_runner_creates_attention_mask_if_missing():
    runner, model = make_runner()

    inputs = {
        "input_ids": torch.tensor([[10, 11, 12]]),
    }

    runner.run_once(inputs, max_new_tokens=10)

    assert torch.equal(
        model.calls[0]["attention_mask"],
        torch.ones((1, 3), dtype=torch.long),
    )


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"input_ids": torch.tensor([10, 11, 12])},
        {"input_ids": torch.empty((1, 0), dtype=torch.long)},
        {"input_ids": torch.ones((2, 3), dtype=torch.long)},
    ],
)
def test_invalid_inputs_are_rejected(inputs):
    runner, _ = make_runner()

    with pytest.raises(ValueError):
        runner.run_once(inputs, max_new_tokens=10)


def test_attention_mask_shape_must_match_input_ids():
    runner, _ = make_runner()

    inputs = {
        "input_ids": torch.ones((1, 3), dtype=torch.long),
        "attention_mask": torch.ones((1, 2), dtype=torch.long),
    }

    with pytest.raises(ValueError):
        runner.run_once(inputs, max_new_tokens=10)


@pytest.mark.parametrize("max_new_tokens", [0, -1, True])
def test_invalid_generation_limit_is_rejected(max_new_tokens):
    runner, _ = make_runner()

    inputs = {
        "input_ids": torch.tensor([[10, 11]]),
    }

    with pytest.raises(ValueError):
        runner.run_once(inputs, max_new_tokens=max_new_tokens)


def test_runner_rejects_tokenizer_without_eos():
    tokenizer = FakeTokenizer()
    tokenizer.eos_token_id = None

    with pytest.raises(ValueError):
        HuggingFaceBaselineRunner(
            model=FakeModel(),
            tokenizer=tokenizer,
            device="cpu",
        )
