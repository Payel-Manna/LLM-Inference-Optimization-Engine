
import pytest

from src.scheduler.request import Request, RequestStatus
from src.scheduler.request_queue import RequestQueue


def make_request(request_id):
    return Request(
        request_id=request_id,
        prompt_token_ids=(1, 2, 3),
        max_new_tokens=10,
    )


def test_enqueue_and_dequeue():
    queue = RequestQueue()
    request = make_request("r1")

    queue.enqueue(request)

    assert len(queue) == 1
    assert queue.contains("r1")

    result = queue.dequeue()

    assert result is request
    assert queue.is_empty
    assert not queue.contains("r1")


def test_fifo_order():
    queue = RequestQueue()

    requests = [make_request(f"r{i}") for i in range(3)]

    for request in requests:
        queue.enqueue(request)

    for request in requests:
        assert queue.dequeue() is request


def test_duplicate_id_rejected():
    queue = RequestQueue()

    queue.enqueue(make_request("r1"))

    with pytest.raises(ValueError):
        queue.enqueue(make_request("r1"))


def test_non_request_rejected():
    queue = RequestQueue()

    with pytest.raises(TypeError):
        queue.enqueue("invalid")


def test_non_queued_request_rejected():
    queue = RequestQueue()
    request = make_request("r1")

    request.cancel()

    with pytest.raises(ValueError):
        queue.enqueue(request)


def test_dequeue_empty_queue():
    queue = RequestQueue()

    assert queue.dequeue() is None


def test_remove_existing_request():
    queue = RequestQueue()
    request = make_request("r1")

    queue.enqueue(request)

    removed = queue.remove("r1")

    assert removed is request
    assert queue.is_empty
    assert not queue.contains("r1")


def test_remove_missing_request():
    queue = RequestQueue()

    assert queue.remove("missing") is None


def test_peek_does_not_remove_request():
    queue = RequestQueue()
    request = make_request("r1")

    queue.enqueue(request)

    assert queue.peek() is request
    assert queue.size == 1


def test_cancelled_request_is_skipped():
    queue = RequestQueue()

    r1 = make_request("r1")
    r2 = make_request("r2")

    queue.enqueue(r1)
    queue.enqueue(r2)

    r1.cancel()

    assert queue.dequeue() is r2
    assert queue.is_empty


def test_clear():
    queue = RequestQueue()

    queue.enqueue(make_request("r1"))
    queue.enqueue(make_request("r2"))

    queue.clear()

    assert queue.is_empty
    assert len(queue) == 0


def test_removed_id_can_be_reused():
    queue = RequestQueue()

    queue.enqueue(make_request("r1"))
    queue.remove("r1")

    new_request = make_request("r1")
    queue.enqueue(new_request)

    assert queue.dequeue() is new_request
