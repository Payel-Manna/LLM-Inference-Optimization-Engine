from dataclasses import dataclass

from src.scheduler.request import Request, RequestStatus
from src.scheduler.request_queue import RequestQueue
from src.scheduler.admission_controller import AdmissionController


@dataclass(frozen=True)
class IterationPlan:
    prefill_requests: tuple[Request, ...]
    decode_requests: tuple[Request, ...]

    @property
    def is_empty(self) -> bool:
        return not self.prefill_requests and not self.decode_requests


class IterationScheduler:
    """
    Coordinates admission, prefill scheduling and decode scheduling.

    Model execution is intentionally outside this class.
    """

    def __init__(
        self,
        admission_controller: AdmissionController,
        max_prefill_requests_per_iteration: int = 1,
    ):
        if not isinstance(admission_controller, AdmissionController):
            raise TypeError(
                "admission_controller must be an AdmissionController."
            )

        if (
            not isinstance(max_prefill_requests_per_iteration, int)
            or isinstance(max_prefill_requests_per_iteration, bool)
            or max_prefill_requests_per_iteration <= 0
        ):
            raise ValueError(
                "max_prefill_requests_per_iteration must be positive."
            )

        self.admission_controller = admission_controller
        self.max_prefill_requests_per_iteration = (
            max_prefill_requests_per_iteration
        )

        self.request_queue = RequestQueue()

        self._prefill_inflight: dict[str, Request] = {}
        self._running: dict[str, Request] = {}

    @property
    def queued_requests(self) -> int:
        return self.request_queue.size

    @property
    def prefill_inflight_requests(self) -> int:
        return len(self._prefill_inflight)

    @property
    def running_requests(self) -> int:
        return len(self._running)

    @property
    def active_requests(self) -> int:
        return self.admission_controller.active_requests

    def submit(self, request: Request) -> bool:
        """
        Admit and enqueue a request.

        If enqueueing fails after admission, release its reservation.
        """
        if not isinstance(request, Request):
            raise TypeError("request must be a Request instance.")

        admitted = self.admission_controller.try_admit(request)

        if not admitted:
            return False

        try:
            self.request_queue.enqueue(request)
        except Exception:
            self.admission_controller.release(request.request_id)
            raise

        return True

    def next_iteration(self) -> IterationPlan:
        """
        Select new prefill work and all currently running decode work.

        Selected requests enter PREFILLING. They become RUNNING only
        after complete_prefill() is called.
        """
        prefill_batch = []

        while (
            len(prefill_batch)
            < self.max_prefill_requests_per_iteration
            and not self.request_queue.is_empty
        ):
            request = self.request_queue.dequeue()

            if request is None:
                break

            request.start_prefill()
            self._prefill_inflight[request.request_id] = request
            prefill_batch.append(request)

        decode_batch = tuple(self._running.values())

        return IterationPlan(
            prefill_requests=tuple(prefill_batch),
            decode_requests=decode_batch,
        )

    def complete_prefill(self, request_id: str) -> Request:
        """Mark prefill execution as complete and enable decoding."""
        request = self._prefill_inflight.pop(request_id, None)

        if request is None:
            raise KeyError(f"No prefill in flight for {request_id!r}.")

        request.finish_prefill()
        self._running[request_id] = request

        return request

    def complete_decode(
        self,
        request_id: str,
        token_id: int,
        eos_token_id: int | None = None,
    ) -> Request:
        """Record one generated token and release terminal requests."""
        request = self._running.get(request_id)

        if request is None:
            raise KeyError(f"No running request with ID {request_id!r}.")

        request.append_token(token_id, eos_token_id=eos_token_id)

        if request.is_terminal:
            del self._running[request_id]
            self.admission_controller.release(request_id)

        return request

    def cancel(self, request_id: str) -> bool:
        """Cancel a queued, prefill-in-flight or running request."""
        request = self.request_queue.remove(request_id)

        if request is None:
            request = self._prefill_inflight.pop(request_id, None)

        if request is None:
            request = self._running.pop(request_id, None)

        if request is None:
            return False

        request.cancel()
        self.admission_controller.release(request_id)

        return True

    def fail(self, request_id: str, error: str) -> bool:
        """Mark a request as failed and release its reservation."""
        request = self.request_queue.remove(request_id)

        if request is None:
            request = self._prefill_inflight.pop(request_id, None)

        if request is None:
            request = self._running.pop(request_id, None)

        if request is None:
            return False

        request.fail(error)
        self.admission_controller.release(request_id)

        return True