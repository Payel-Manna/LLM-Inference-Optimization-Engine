
import pytest

from src.scheduler.request import Request, RequestStatus


def create_request():
    return Request(
        request_id="request-1",
        prompt_token_ids=(10, 20, 30),
        max_new_tokens=3,
    )


def test_request_initial_state():
    request = create_request()

    assert request.status == RequestStatus.QUEUED
    assert request.prompt_length == 3
    assert request.generated_tokens == 0
    assert request.remaining_tokens == 3
    assert not request.is_terminal


def test_request_prefill_lifecycle():
    request = create_request()

    request.start_prefill()

    assert request.status == RequestStatus.PREFILLING

    request.finish_prefill()

    assert request.status == RequestStatus.RUNNING


def test_request_completes_at_max_tokens():
    request = create_request()
    request.start_prefill()
    request.finish_prefill()

    request.append_token(101)
    request.append_token(102)

    assert request.status == RequestStatus.RUNNING
    assert request.remaining_tokens == 1

    request.append_token(103)

    assert request.status == RequestStatus.COMPLETED
    assert request.generated_tokens == 3
    assert request.remaining_tokens == 0


def test_request_completes_on_eos():
    request = create_request()
    request.start_prefill()
    request.finish_prefill()

    request.append_token(101, eos_token_id=101)

    assert request.status == RequestStatus.COMPLETED
    assert request.generated_tokens == 1


def test_request_can_be_cancelled_while_queued():
    request = create_request()

    request.cancel()

    assert request.status == RequestStatus.CANCELLED
    assert request.is_terminal


def test_request_can_be_cancelled_while_running():
    request = create_request()
    request.start_prefill()
    request.finish_prefill()

    request.cancel()

    assert request.status == RequestStatus.CANCELLED


def test_request_can_fail():
    request = create_request()
    request.start_prefill()

    request.fail("GPU execution failed")

    assert request.status == RequestStatus.FAILED
    assert request.error == "GPU execution failed"


def test_cannot_start_prefill_twice():
    request = create_request()
    request.start_prefill()

    with pytest.raises(RuntimeError):
        request.start_prefill()


def test_cannot_append_token_before_prefill():
    request = create_request()

    with pytest.raises(RuntimeError):
        request.append_token(101)


def test_cannot_append_after_completion():
    request = create_request()
    request.start_prefill()
    request.finish_prefill()

    request.append_token(101, eos_token_id=101)

    with pytest.raises(RuntimeError):
        request.append_token(102)


def test_cannot_cancel_completed_request():
    request = create_request()
    request.start_prefill()
    request.finish_prefill()

    for token in (101, 102, 103):
        request.append_token(token)

    with pytest.raises(RuntimeError):
        request.cancel()


def test_invalid_max_new_tokens():
    with pytest.raises(ValueError):
        Request("bad", (1, 2), 0)


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        Request("bad", (), 10)


def test_invalid_request_id_rejected():
    with pytest.raises(ValueError):
        Request("", (1, 2), 10)
