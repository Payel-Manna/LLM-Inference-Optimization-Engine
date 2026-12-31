import pytest

from src.scheduler.request import Request, RequestStatus
from src.scheduler.admission_controller import AdmissionController
from src.scheduler.iteration_scheduler import IterationScheduler


def make_request(request_id, prompt_length=5, max_new_tokens=3):
    return Request(
        request_id=request_id,
        prompt_token_ids=tuple(range(prompt_length)),
        max_new_tokens=max_new_tokens,
    )


def make_scheduler(max_active=5, max_tokens=100, max_prefill=1):
    controller = AdmissionController(max_active, max_tokens)

    return IterationScheduler(
        admission_controller=controller,
        max_prefill_requests_per_iteration=max_prefill,
    )


def test_submit_admits_and_queues_request():
    scheduler = make_scheduler()
    request = make_request("r1")

    assert scheduler.submit(request) is True
    assert scheduler.queued_requests == 1
    assert scheduler.active_requests == 1
    assert request.status == RequestStatus.QUEUED


def test_rejects_request_when_admission_fails():
    scheduler = make_scheduler(max_active=1)

    assert scheduler.submit(make_request("r1")) is True
    assert scheduler.submit(make_request("r2")) is False

    assert scheduler.queued_requests == 1
    assert scheduler.active_requests == 1


def test_next_iteration_selects_prefill_request():
    scheduler = make_scheduler()
    request = make_request("r1")
    scheduler.submit(request)

    plan = scheduler.next_iteration()

    assert plan.prefill_requests == (request,)
    assert plan.decode_requests == ()
    assert request.status == RequestStatus.PREFILLING
    assert scheduler.prefill_inflight_requests == 1


def test_prefill_request_is_not_decoded_before_completion():
    scheduler = make_scheduler()
    request = make_request("r1")
    scheduler.submit(request)

    plan = scheduler.next_iteration()

    assert plan.prefill_requests == (request,)
    assert plan.decode_requests == ()

    next_plan = scheduler.next_iteration()

    assert next_plan.prefill_requests == ()
    assert next_plan.decode_requests == ()


def test_complete_prefill_enables_decode():
    scheduler = make_scheduler()
    request = make_request("r1")
    scheduler.submit(request)

    scheduler.next_iteration()
    completed = scheduler.complete_prefill("r1")

    assert completed is request
    assert request.status == RequestStatus.RUNNING
    assert scheduler.prefill_inflight_requests == 0
    assert scheduler.running_requests == 1

    plan = scheduler.next_iteration()
    assert plan.decode_requests == (request,)


def test_multiple_requests_are_prefilled_across_iterations():
    scheduler = make_scheduler(max_prefill=1)

    r1 = make_request("r1")
    r2 = make_request("r2")

    scheduler.submit(r1)
    scheduler.submit(r2)

    first = scheduler.next_iteration()
    second = scheduler.next_iteration()

    assert first.prefill_requests == (r1,)
    assert second.prefill_requests == (r2,)


def test_running_requests_are_scheduled_for_decode():
    scheduler = make_scheduler(max_prefill=2)

    r1 = make_request("r1")
    r2 = make_request("r2")

    scheduler.submit(r1)
    scheduler.submit(r2)

    scheduler.next_iteration()
    scheduler.complete_prefill("r1")
    scheduler.complete_prefill("r2")

    plan = scheduler.next_iteration()

    assert plan.decode_requests == (r1, r2)


def test_decode_completion_records_token():
    scheduler = make_scheduler()
    request = make_request("r1", max_new_tokens=3)

    scheduler.submit(request)
    scheduler.next_iteration()
    scheduler.complete_prefill("r1")

    scheduler.complete_decode("r1", token_id=42)

    assert request.generated_token_ids == [42]
    assert request.status == RequestStatus.RUNNING


def test_max_tokens_completes_and_releases_request():
    scheduler = make_scheduler()
    request = make_request("r1", max_new_tokens=2)

    scheduler.submit(request)
    scheduler.next_iteration()
    scheduler.complete_prefill("r1")

    scheduler.complete_decode("r1", token_id=10)
    scheduler.complete_decode("r1", token_id=11)

    assert request.status == RequestStatus.COMPLETED
    assert scheduler.running_requests == 0
    assert scheduler.active_requests == 0


def test_eos_completes_and_releases_request():
    scheduler = make_scheduler()
    request = make_request("r1", max_new_tokens=10)

    scheduler.submit(request)
    scheduler.next_iteration()
    scheduler.complete_prefill("r1")

    scheduler.complete_decode("r1", token_id=99, eos_token_id=99)

    assert request.status == RequestStatus.COMPLETED
    assert scheduler.active_requests == 0


def test_cancel_queued_request_releases_capacity():
    scheduler = make_scheduler()
    request = make_request("r1")

    scheduler.submit(request)

    assert scheduler.cancel("r1") is True
    assert request.status == RequestStatus.CANCELLED
    assert scheduler.queued_requests == 0
    assert scheduler.active_requests == 0


def test_cancel_running_request_releases_capacity():
    scheduler = make_scheduler()
    request = make_request("r1")

    scheduler.submit(request)
    scheduler.next_iteration()
    scheduler.complete_prefill("r1")

    assert scheduler.cancel("r1") is True
    assert request.status == RequestStatus.CANCELLED
    assert scheduler.running_requests == 0
    assert scheduler.active_requests == 0


def test_fail_request_releases_capacity():
    scheduler = make_scheduler()
    request = make_request("r1")

    scheduler.submit(request)
    scheduler.next_iteration()
    scheduler.complete_prefill("r1")

    assert scheduler.fail("r1", "Model execution failed") is True
    assert request.status == RequestStatus.FAILED
    assert scheduler.running_requests == 0
    assert scheduler.active_requests == 0


def test_unknown_request_cannot_be_cancelled_or_failed():
    scheduler = make_scheduler()

    assert scheduler.cancel("unknown") is False
    assert scheduler.fail("unknown", "error") is False


def test_invalid_prefill_limit_is_rejected():
    controller = AdmissionController(5, 100)

    with pytest.raises(ValueError):
        IterationScheduler(controller, max_prefill_requests_per_iteration=0)


def test_invalid_admission_controller_is_rejected():
    with pytest.raises(TypeError):
        IterationScheduler("invalid")