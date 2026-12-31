
from collections import deque

from src.scheduler.request import Request, RequestStatus


class RequestQueue:
    """FIFO queue for incoming inference requests."""

    def __init__(self):
        self._queue: deque[Request] = deque()
        self._request_ids: set[str] = set()

    def enqueue(self, request: Request) -> None:
        if not isinstance(request, Request):
            raise TypeError("Only Request objects can be enqueued.")

        if request.status != RequestStatus.QUEUED:
            raise ValueError("Only QUEUED requests can be enqueued.")

        if request.request_id in self._request_ids:
            raise ValueError(
                f"Duplicate request ID: {request.request_id}"
            )

        self._queue.append(request)
        self._request_ids.add(request.request_id)

    def dequeue(self) -> Request | None:
        while self._queue:
            request = self._queue.popleft()
            self._request_ids.remove(request.request_id)

            # Skip requests cancelled while waiting in the queue.
            if request.status == RequestStatus.QUEUED:
                return request

        return None

    def remove(self, request_id: str) -> Request | None:
        for request in self._queue:
            if request.request_id == request_id:
                self._queue.remove(request)
                self._request_ids.remove(request_id)
                return request

        return None

    def contains(self, request_id: str) -> bool:
        return request_id in self._request_ids

    def peek(self) -> Request | None:
        while self._queue and self._queue[0].status != RequestStatus.QUEUED:
            request = self._queue.popleft()
            self._request_ids.remove(request.request_id)

        return self._queue[0] if self._queue else None

    @property
    def size(self) -> int:
        return len(self._queue)

    @property
    def is_empty(self) -> bool:
        return not self._queue

    def clear(self) -> None:
        self._queue.clear()
        self._request_ids.clear()

    def __len__(self) -> int:
        return self.size
