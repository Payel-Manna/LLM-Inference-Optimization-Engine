
from dataclasses import dataclass, field
from enum import Enum, auto


class RequestStatus(Enum):
    QUEUED = auto()
    PREFILLING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    CANCELLED = auto()
    FAILED = auto()


@dataclass
class Request:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int

    status: RequestStatus = RequestStatus.QUEUED
    generated_token_ids: list[int] = field(default_factory=list)
    error: str | None = None

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string.")

        self.prompt_token_ids = tuple(self.prompt_token_ids)

        if not self.prompt_token_ids:
            raise ValueError("Prompt must contain at least one token.")

        if any(
            not isinstance(token, int) or isinstance(token, bool)
            for token in self.prompt_token_ids
        ):
            raise TypeError("Prompt token IDs must be integers.")

        if (
            not isinstance(self.max_new_tokens, int)
            or isinstance(self.max_new_tokens, bool)
            or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

    @property
    def prompt_length(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def generated_tokens(self) -> int:
        return len(self.generated_token_ids)

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            RequestStatus.COMPLETED,
            RequestStatus.CANCELLED,
            RequestStatus.FAILED,
        }

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_new_tokens - self.generated_tokens)

    def start_prefill(self) -> None:
        if self.status != RequestStatus.QUEUED:
            raise RuntimeError(
                f"Cannot start prefill from {self.status.name}."
            )

        self.status = RequestStatus.PREFILLING

    def finish_prefill(self) -> None:
        if self.status != RequestStatus.PREFILLING:
            raise RuntimeError(
                f"Cannot finish prefill from {self.status.name}."
            )

        self.status = RequestStatus.RUNNING

    def append_token(self, token_id: int, eos_token_id: int | None = None) -> None:
        if self.status != RequestStatus.RUNNING:
            raise RuntimeError(
                f"Cannot append tokens when status is {self.status.name}."
            )

        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("token_id must be an integer.")

        self.generated_token_ids.append(token_id)

        if (
            token_id == eos_token_id
            or self.generated_tokens >= self.max_new_tokens
        ):
            self.status = RequestStatus.COMPLETED

    def cancel(self) -> None:
        if self.is_terminal:
            raise RuntimeError(
                f"Cannot cancel terminal request: {self.status.name}."
            )

        self.status = RequestStatus.CANCELLED

    def fail(self, error: str) -> None:
        if self.is_terminal:
            raise RuntimeError(
                f"Cannot fail terminal request: {self.status.name}."
            )

        if not error:
            raise ValueError("An error description is required.")

        self.error = error
        self.status = RequestStatus.FAILED
