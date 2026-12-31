
import pytest
import torch

from src.scheduler.request import Request
from src.scheduler.iteration_scheduler import IterationPlan
from src.scheduler.batch_builder import BatchBuilder


def make_prefill_request(request_id, tokens):
    request = Request(
        request_id=request_id,
        prompt_token_ids=tuple(tokens),
        max_new_tokens=10,
    )
    request.start_prefill()
    return request


def make_decode_request(request_id, prompt_tokens, generated_tokens):
    request = Request(
        request_id=request_id,
        prompt_token_ids=tuple(prompt_tokens),
        max_new_tokens=10,
    )

    request.start_prefill()
    request.finish_prefill()

    for token in generated_tokens:
        request.append_token(token)

    return request


def test_build_variable_length_prefill_batch():
    builder = BatchBuilder(pad_token_id=0)

    r1 = make_prefill_request("A", [10, 20, 30])
    r2 = make_prefill_request("B", [40, 50])
    r3 = make_prefill_request("C", [60, 70, 80, 90])

    batch = builder.build_prefill([r1, r2, r3])

    expected_input_ids = torch.tensor([
        [0, 10, 20, 30],
        [0, 0, 40, 50],
        [60, 70, 80, 90],
    ])

    expected_attention_mask = torch.tensor([
        [0, 1, 1, 1],
        [0, 0, 1, 1],
        [1, 1, 1, 1],
    ])

    assert torch.equal(batch.input_ids, expected_input_ids)
    assert torch.equal(
        batch.attention_mask,
        expected_attention_mask,
    )

    assert batch.request_ids == ("A", "B", "C")
    assert batch.prompt_lengths == (3, 2, 4)
    assert batch.batch_size == 3


def test_prefill_batch_preserves_request_order():
    builder = BatchBuilder(pad_token_id=0)

    requests = [
        make_prefill_request("B", [4, 5]),
        make_prefill_request("A", [1, 2, 3]),
    ]

    batch = builder.build_prefill(requests)

    assert batch.request_ids == ("B", "A")
    assert batch.input_ids.tolist() == [
        [0, 4, 5],
        [1, 2, 3],
    ]


def test_empty_prefill_batch():
    builder = BatchBuilder(pad_token_id=0)

    batch = builder.build_prefill([])

    assert batch.input_ids.shape == (0, 0)
    assert batch.attention_mask.shape == (0, 0)
    assert batch.request_ids == ()
    assert batch.batch_size == 0


def test_build_decode_batch():
    builder = BatchBuilder(pad_token_id=0)

    r1 = make_decode_request("A", [10, 20], [30, 40])
    r2 = make_decode_request("B", [50], [60])

    batch = builder.build_decode([r1, r2])

    assert batch.input_ids.shape == (2, 1)
    assert batch.input_ids.tolist() == [[40], [60]]

    assert batch.request_ids == ("A", "B")
    assert batch.sequence_ids == ("A", "B")
    assert batch.batch_size == 2


def test_empty_decode_batch():
    builder = BatchBuilder(pad_token_id=0)

    batch = builder.build_decode([])

    assert batch.input_ids.shape == (0, 1)
    assert batch.request_ids == ()
    assert batch.sequence_ids == ()
    assert batch.batch_size == 0


def test_decode_rejects_request_without_generated_token():
    builder = BatchBuilder(pad_token_id=0)

    request = make_prefill_request("A", [10, 20])
    request.finish_prefill()

    with pytest.raises(ValueError, match="no generated token"):
        builder.build_decode([request])


def test_prefill_rejects_non_prefilling_request():
    builder = BatchBuilder(pad_token_id=0)

    request = Request("A", (10, 20), 5)

    with pytest.raises(ValueError, match="PREFILLING"):
        builder.build_prefill([request])


def test_decode_rejects_non_running_request():
    builder = BatchBuilder(pad_token_id=0)

    request = make_prefill_request("A", [10])
    
    with pytest.raises(ValueError, match="RUNNING"):
        builder.build_decode([request])


def test_duplicate_request_ids_rejected():
    builder = BatchBuilder(pad_token_id=0)

    r1 = make_prefill_request("A", [10])
    r2 = make_prefill_request("A", [20])

    with pytest.raises(ValueError, match="Duplicate"):
        builder.build_prefill([r1, r2])


def test_build_iteration_batch():
    builder = BatchBuilder(pad_token_id=0)

    prefill_request = make_prefill_request("A", [10, 20])
    decode_request = make_decode_request("B", [30], [40])

    plan = IterationPlan(
        prefill_requests=(prefill_request,),
        decode_requests=(decode_request,),
    )

    batch = builder.build(plan)

    assert batch.prefill.request_ids == ("A",)
    assert batch.decode.request_ids == ("B",)


def test_same_request_cannot_be_in_prefill_and_decode():
    builder = BatchBuilder(pad_token_id=0)

    request = make_prefill_request("A", [10, 20])
    request.finish_prefill()
    request.append_token(30)

    plan = IterationPlan(
        prefill_requests=(request,),
        decode_requests=(request,),
    )

    with pytest.raises(ValueError, match="both prefill and decode"):
        builder.build(plan)


def test_invalid_padding_token_id():
    with pytest.raises(ValueError):
        BatchBuilder(pad_token_id=-1)

    with pytest.raises(ValueError):
        BatchBuilder(pad_token_id=True)


def test_invalid_plan_rejected():
    builder = BatchBuilder(pad_token_id=0)

    with pytest.raises(TypeError):
        builder.build("invalid")
