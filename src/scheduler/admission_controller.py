from src.scheduler.request import Request


class AdmissionController:
    """
    Tracks logical resource reservations for admitted requests.

    This controller does not allocate physical KV-cache blocks.
    """

    def __init__(
        self,
        max_active_requests: int,
        max_reserved_tokens: int,
    ):
        if (
            not isinstance(max_active_requests, int)
            or isinstance(max_active_requests, bool)
            or max_active_requests <= 0
        ):
            raise ValueError("max_active_requests must be a positive integer.")

        if (
            not isinstance(max_reserved_tokens, int)
            or isinstance(max_reserved_tokens, bool)
            or max_reserved_tokens <= 0
        ):
            raise ValueError("max_reserved_tokens must be a positive integer.")

        self.max_active_requests = max_active_requests
        self.max_reserved_tokens = max_reserved_tokens

        # request_id -> reserved token count
        self._reservations: dict[str, int] = {}
        self._reserved_tokens = 0

    @property
    def active_requests(self) -> int:
        return len(self._reservations)

    @property
    def reserved_tokens(self) -> int:
        return self._reserved_tokens

    @property
    def available_tokens(self) -> int:
        return self.max_reserved_tokens - self._reserved_tokens

    def contains(self, request_id: str) -> bool:
        return request_id in self._reservations

    def can_admit(self, request: Request) -> bool:
        if not isinstance(request, Request):
            raise TypeError("request must be a Request instance.")

        required_tokens = request.prompt_length + request.max_new_tokens

        return (
            request.request_id not in self._reservations
            and self.active_requests < self.max_active_requests
            and required_tokens <= self.available_tokens
        )

    def try_admit(self, request: Request) -> bool:
        """
        Reserve capacity for a request.

        Returns False if capacity is unavailable.
        Raises ValueError if the request has already been admitted.
        """
        if not isinstance(request, Request):
            raise TypeError("request must be a Request instance.")

        if request.request_id in self._reservations:
            raise ValueError(
                f"Request {request.request_id!r} is already admitted."
            )

        required_tokens = request.prompt_length + request.max_new_tokens

        if self.active_requests >= self.max_active_requests:
            return False

        if required_tokens > self.available_tokens:
            return False

        self._reservations[request.request_id] = required_tokens
        self._reserved_tokens += required_tokens

        return True

    def release(self, request_id: str) -> bool:
        """
        Release a request's reservation.

        Returns False if the request was not admitted.
        """
        if request_id not in self._reservations:
            return False

        reserved = self._reservations.pop(request_id)
        self._reserved_tokens -= reserved

        return True

    def reset(self) -> None:
        self._reservations.clear()
        self._reserved_tokens = 0