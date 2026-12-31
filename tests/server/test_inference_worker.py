
from threading import get_ident

import pytest
import time

from src.server.inference_worker import InferenceWorker
from src.scheduler.request import Request
from threading import Event
from concurrent.futures import ThreadPoolExecutor

class FakeScheduler:
    def __init__(self):
        self.active_requests = 0





class FakeEngine:
    def __init__(self, iteration_delay=0.005):
        self.remaining_iterations = {}
        self.scheduler = FakeScheduler()
        self.worker_thread_ids = set()
        self.iteration_delay = iteration_delay

    def submit(self, request):
        if request.request_id in self.remaining_iterations:
            return False

        self.remaining_iterations[request.request_id] = (
            request.max_new_tokens
        )

        self.scheduler.active_requests = len(self.remaining_iterations)
        return True

    def cancel(self, request_id):
        if request_id not in self.remaining_iterations:
            return False

        del self.remaining_iterations[request_id]
        self.scheduler.active_requests = len(self.remaining_iterations)

        return True

    def run_iteration(self):
        self.worker_thread_ids.add(get_ident())

        # Simulate a small amount of inference work.
        # Do not block waiting for commands or events.
        time.sleep(self.iteration_delay)

        for request_id in list(self.remaining_iterations):
            self.remaining_iterations[request_id] -= 1

            if self.remaining_iterations[request_id] <= 0:
                del self.remaining_iterations[request_id]

        self.scheduler.active_requests = len(self.remaining_iterations)
             
def make_request(request_id, max_new_tokens=2):
    return Request(
        request_id=request_id,
        prompt_token_ids=(1, 2, 3),
        max_new_tokens=max_new_tokens,
    )


def test_worker_starts_and_stops():
    engine = FakeEngine()
    worker = InferenceWorker(engine)

    worker.start()

    assert worker.is_ready

    worker.stop(timeout=2)

    assert not worker.is_alive


def test_worker_submits_request():
    engine = FakeEngine()
    worker = InferenceWorker(engine)
    worker.start()

    try:
        request = make_request("request-1")

        assert worker.submit(request).result(timeout=2) is True

        # Shutdown drains the remaining iterations.
        worker.stop(timeout=2)

        assert engine.scheduler.active_requests == 0

    finally:
        if worker.is_alive:
            worker.stop(timeout=2)


def test_worker_cancels_request():
    engine = FakeEngine(iteration_delay=0.01)
    worker = InferenceWorker(engine)
    worker.start()

    try:
        request = make_request("request-2", max_new_tokens=100)

        assert worker.submit(request).result(timeout=2) is True

        # The request has 100 simulated iterations.
        # The worker gets time to process cancellation between iterations.
        assert worker.cancel("request-2").result(timeout=2) is True

        assert engine.scheduler.active_requests == 0

    finally:
        worker.stop(timeout=2)
        
def test_engine_operations_run_on_worker_thread():
    engine = FakeEngine()
    worker = InferenceWorker(engine)
    caller_thread_id = get_ident()

    worker.start()

    try:
        request = make_request("request-3", max_new_tokens=2)

        worker.submit(request).result(timeout=2)
        worker.stop(timeout=2)

        assert engine.worker_thread_ids
        assert caller_thread_id not in engine.worker_thread_ids
        assert len(engine.worker_thread_ids) == 1

    finally:
        if worker.is_alive:
            worker.stop(timeout=2)


def test_invalid_request_is_rejected():
    worker = InferenceWorker(FakeEngine())
    worker.start()

    try:
        with pytest.raises(TypeError):
            worker.submit("not-a-request")

    finally:
        worker.stop(timeout=2)


def test_worker_rejects_submission_after_shutdown():
    worker = InferenceWorker(FakeEngine())
    worker.start()

    worker.stop(timeout=2)

    with pytest.raises(RuntimeError):
        worker.submit(make_request("late-request"))
        

def test_worker_accepts_concurrent_submissions():
    engine = FakeEngine(iteration_delay=0.001)
    worker = InferenceWorker(engine)

    worker.start()

    try:
        requests = [
            make_request(f"concurrent-{i}", max_new_tokens=2)
            for i in range(10)
        ]

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = list(
                executor.map(worker.submit, requests)
            )

        results = [
            future.result(timeout=5)
            for future in futures
        ]

        assert all(results)

        worker.stop(timeout=5)
        assert engine.scheduler.active_requests == 0

    finally:
        if worker.is_alive:
            worker.stop(timeout=5)


def test_worker_cancel_unknown_request():
    worker = InferenceWorker(FakeEngine())
    worker.start()

    try:
        assert worker.cancel("unknown-request").result(timeout=2) is False
    finally:
        worker.stop(timeout=2)


def test_worker_callback_failure_does_not_crash_worker():
    engine = FakeEngine()

    def failing_callback(result):
        raise ValueError("simulated callback failure")

    worker = InferenceWorker(
        engine,
        on_iteration=failing_callback,
    )

    worker.start()

    try:
        request = make_request("callback-test", max_new_tokens=2)

        assert worker.submit(request).result(timeout=2) is True

        worker.stop(timeout=2)

        assert worker.state == "stopped"
        assert isinstance(worker.callback_error, ValueError)

    finally:
        if worker.is_alive:
            worker.stop(timeout=2)


def test_worker_repeated_shutdown_is_safe():
    worker = InferenceWorker(FakeEngine())
    worker.start()

    worker.stop(timeout=2)
    worker.stop(timeout=2)

    assert worker.state == "stopped"
    assert not worker.is_alive
        
