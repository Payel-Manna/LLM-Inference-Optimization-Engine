import pytest

from src.scheduler.request import Request
from src.scheduler.admission_controller import AdmissionController


def make_request(request_id, prompt_length=10, max_new_tokens=20):
    return Request(
        request_id=request_id,
        prompt_token_ids=tuple(range(prompt_length)),
        max_new_tokens=max_new_tokens,
    )


def test_admits_request_with_available_capacity():
    controller = AdmissionController(2, 100)
    request = make_request("r1", 10, 20)

    assert controller.try_admit(request) is True
    assert controller.active_requests == 1
    assert controller.reserved_tokens == 30


def test_rejects_request_when_active_request_limit_reached():
    controller = AdmissionController(1, 100)

    assert controller.try_admit(make_request("r1")) is True
    assert controller.try_admit(make_request("r2")) is False

    assert controller.active_requests == 1


def test_rejects_request_when_token_budget_exceeded():
    controller = AdmissionController(5, 50)

    assert controller.try_admit(make_request("r1", 20, 20)) is True
    assert controller.try_admit(make_request("r2", 10, 10)) is False

    assert controller.reserved_tokens == 40
    assert controller.available_tokens == 10


def test_exact_token_budget_is_allowed():
    controller = AdmissionController(2, 30)

    assert controller.try_admit(make_request("r1", 10, 20)) is True
    assert controller.reserved_tokens == 30
    assert controller.available_tokens == 0


def test_releases_reservation():
    controller = AdmissionController(2, 100)
    request = make_request("r1", 10, 20)

    controller.try_admit(request)

    assert controller.release("r1") is True
    assert controller.active_requests == 0
    assert controller.reserved_tokens == 0


def test_released_capacity_can_be_reused():
    controller = AdmissionController(1, 50)

    assert controller.try_admit(make_request("r1", 20, 20)) is True
    assert controller.try_admit(make_request("r2", 10, 10)) is False

    controller.release("r1")

    assert controller.try_admit(make_request("r2", 10, 10)) is True


def test_duplicate_admission_is_rejected():
    controller = AdmissionController(2, 100)
    request = make_request("r1")

    assert controller.try_admit(request) is True

    with pytest.raises(ValueError):
        controller.try_admit(request)


def test_unknown_request_release_returns_false():
    controller = AdmissionController(2, 100)

    assert controller.release("unknown") is False


def test_invalid_request_type_is_rejected():
    controller = AdmissionController(2, 100)

    with pytest.raises(TypeError):
        controller.try_admit("not a request")


def test_constructor_rejects_invalid_limits():
    with pytest.raises(ValueError):
        AdmissionController(0, 100)

    with pytest.raises(ValueError):
        AdmissionController(2, 0)


def test_reset_releases_all_reservations():
    controller = AdmissionController(3, 100)

    controller.try_admit(make_request("r1", 10, 20))
    controller.try_admit(make_request("r2", 5, 15))

    controller.reset()

    assert controller.active_requests == 0
    assert controller.reserved_tokens == 0
    assert controller.available_tokens == 100


def test_can_admit_does_not_reserve_capacity():
    controller = AdmissionController(2, 100)
    request = make_request("r1", 10, 20)

    assert controller.can_admit(request) is True
    assert controller.active_requests == 0
    assert controller.reserved_tokens == 0