
from dataclasses import dataclass

import torch

from src.scheduler.request import Request, RequestStatus
from src.scheduler.iteration_scheduler import IterationPlan


@dataclass(frozen=True)
class PrefillBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    request_ids: tuple[str, ...]
    prompt_lengths: tuple[int, ...]

    @property
    def batch_size(self) -> int:
        return len(self.request_ids)


@dataclass(frozen=True)
class DecodeBatch:
    input_ids: torch.Tensor
    request_ids: tuple[str, ...]
    sequence_ids: tuple[str, ...]

    @property
    def batch_size(self) -> int:
        return len(self.request_ids)


@dataclass(frozen=True)
class IterationBatch:
    prefill: PrefillBatch
    decode: DecodeBatch


class BatchBuilder:
    """
    Converts scheduler iteration plans into model input batches.

    Prefill:
        Left-padded prompt sequences.

    Decode:
        One previously generated token per running request.

    This class does not execute the model or modify request state.
    """

    def __init__(self, pad_token_id: int):
        if (
            not isinstance(pad_token_id, int)
            or isinstance(pad_token_id, bool)
            or pad_token_id < 0
        ):
            raise ValueError("pad_token_id must be a non-negative integer.")

        self.pad_token_id = pad_token_id

    @staticmethod
    def _validate_requests(requests, expected_status, batch_name):
        requests = tuple(requests)

        seen_ids = set()

        for request in requests:
            if not isinstance(request, Request):
                raise TypeError(
                    f"{batch_name} batch must contain Request objects."
                )

            if request.status != expected_status:
                raise ValueError(
                    f"Request {request.request_id!r} must be "
                    f"{expected_status.name}, got {request.status.name}."
                )

            if request.request_id in seen_ids:
                raise ValueError(
                    f"Duplicate request ID: {request.request_id!r}."
                )

            seen_ids.add(request.request_id)

        return requests

    def build_prefill(self, requests) -> PrefillBatch:
        requests = self._validate_requests(
            requests,
            RequestStatus.PREFILLING,
            "Prefill",
        )

        if not requests:
            return PrefillBatch(
                input_ids=torch.empty((0, 0), dtype=torch.long),
                attention_mask=torch.empty((0, 0), dtype=torch.long),
                request_ids=(),
                prompt_lengths=(),
            )

        prompt_lengths = tuple(
            request.prompt_length for request in requests
        )

        max_length = max(prompt_lengths)

        padded_prompts = []
        attention_masks = []

        for request in requests:
            tokens = list(request.prompt_token_ids)
            padding_length = max_length - len(tokens)

            padded_prompts.append(
                [self.pad_token_id] * padding_length + tokens
            )

            attention_masks.append(
                [0] * padding_length + [1] * len(tokens)
            )

        return PrefillBatch(
            input_ids=torch.tensor(
                padded_prompts,
                dtype=torch.long,
            ),
            attention_mask=torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
            request_ids=tuple(
                request.request_id for request in requests
            ),
            prompt_lengths=prompt_lengths,
        )

    def build_decode(self, requests) -> DecodeBatch:
        requests = self._validate_requests(
            requests,
            RequestStatus.RUNNING,
            "Decode",
        )

        input_tokens = []

        for request in requests:
            if not request.generated_token_ids:
                raise ValueError(
                    f"Request {request.request_id!r} has no generated "
                    "token yet. Sample its first token from prefill "
                    "logits before adding it to a decode batch."
                )

            input_tokens.append(
                request.generated_token_ids[-1]
            )

        return DecodeBatch(
            input_ids=torch.tensor(
                input_tokens,
                dtype=torch.long,
            ).reshape(-1, 1),
            request_ids=tuple(
                request.request_id for request in requests
            ),
            # The current architecture uses request_id as sequence_id.
            sequence_ids=tuple(
                request.request_id for request in requests
            ),
        )

    def build(self, plan: IterationPlan) -> IterationBatch:
        if not isinstance(plan, IterationPlan):
            raise TypeError("plan must be an IterationPlan.")

        prefill_ids = {
            request.request_id
            for request in plan.prefill_requests
        }

        decode_ids = {
            request.request_id
            for request in plan.decode_requests
        }

        if prefill_ids.intersection(decode_ids):
            raise ValueError(
                "A request cannot appear in both prefill and decode."
            )

        return IterationBatch(
            prefill=self.build_prefill(plan.prefill_requests),
            decode=self.build_decode(plan.decode_requests),
        )
