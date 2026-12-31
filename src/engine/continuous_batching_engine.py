from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from src.memory.batched_paged_cache_adapter import BatchedPagedCacheAdapter
from src.memory.paged_cache_manager import PagedCacheManager
from src.scheduler.batch_builder import BatchBuilder
from src.scheduler.iteration_scheduler import IterationPlan, IterationScheduler
from src.scheduler.request import Request


@dataclass(frozen=True)
class IterationResult:
    """Observable result of one scheduler iteration."""

    prefill_request_ids: tuple[str, ...]
    decode_request_ids: tuple[str, ...]
    new_tokens: dict[str, int] = field(default_factory=dict)
    completed_request_ids: tuple[str, ...] = ()
    failed_request_ids: tuple[str, ...] = ()


class ContinuousBatchingEngine:
    """Synchronous iteration-level continuous batching over a causal LM.

    New requests can enter a prefill batch while existing requests enter a
    decode batch in the same scheduler iteration. Prefill and decode are
    separate model forwards; each forward batches all requests of its kind.

    Each request owns an independent sequence in ``PagedCacheManager``. The
    adapter gathers those sequences into a padded dense batch for the model's
    current Hugging Face attention implementation.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        cache_manager: PagedCacheManager,
        scheduler: IterationScheduler,
        pad_token_id: int,
        eos_token_ids: int | list[int] | tuple[int, ...] | set[int] | None = None,
        device: str | torch.device | None = None,
    ):
        if not isinstance(cache_manager, PagedCacheManager):
            raise TypeError("cache_manager must be a PagedCacheManager.")
        if not isinstance(scheduler, IterationScheduler):
            raise TypeError("scheduler must be an IterationScheduler.")
        if scheduler.admission_controller.max_active_requests > cache_manager.config.max_batch_size:
            raise ValueError(
                "Admission max_active_requests cannot exceed paged cache max_batch_size."
            )
        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool) or pad_token_id < 0:
            raise ValueError("pad_token_id must be a non-negative integer.")

        self.model = model
        self.tokenizer = tokenizer
        self.cache_manager = cache_manager
        self.scheduler = scheduler
        self.batch_builder = BatchBuilder(pad_token_id)

        if eos_token_ids is None:
            eos_token_ids = getattr(tokenizer, "eos_token_id", None)
        if eos_token_ids is None:
            self.eos_token_ids: set[int] = set()
        elif isinstance(eos_token_ids, int):
            self.eos_token_ids = {eos_token_ids}
        else:
            self.eos_token_ids = {int(token_id) for token_id in eos_token_ids}

        if device is None:
            try:
                device = next(model.parameters()).device
            except (AttributeError, StopIteration):
                device = "cpu"
        self.device = torch.device(device)
        self._requests: dict[str, Request] = {}

    def submit(self, request: Request) -> bool:
        """Admit and enqueue a request."""
        if not isinstance(request, Request):
            raise TypeError("request must be a Request instance.")
        if request.prompt_length + request.max_new_tokens > self.cache_manager.config.max_sequence_length:
            raise ValueError(
                "prompt_length + max_new_tokens exceeds paged cache max_sequence_length."
            )
        admitted = self.scheduler.submit(request)
        if admitted:
            self._requests[request.request_id] = request
        return admitted

    def cancel(self, request_id: str) -> bool:
        """Cancel a request and immediately release its physical KV blocks."""
        cancelled = self.scheduler.cancel(request_id)
        if cancelled:
            self._release_cache_if_present(request_id)
        return cancelled

    def run_iteration(self) -> IterationResult:
        """Run one prefill/decode scheduling iteration."""
        plan = self.scheduler.next_iteration()
        new_tokens: dict[str, int] = {}
        failed: list[str] = []

        # Prefill newcomers first. Existing decode requests remain a separate
        # batch and are still processed in this same scheduler iteration.
        if plan.prefill_requests:
            tokens, failed_ids = self._run_prefill(plan.prefill_requests)
            new_tokens.update(tokens)
            failed.extend(failed_ids)

        if plan.decode_requests:
            tokens, failed_ids = self._run_decode(plan.decode_requests)
            new_tokens.update(tokens)
            failed.extend(failed_ids)

        completed = tuple(
            request_id
            for request_id, token_id in new_tokens.items()
            if self._requests[request_id].is_terminal
        )

        return IterationResult(
            prefill_request_ids=tuple(r.request_id for r in plan.prefill_requests),
            decode_request_ids=tuple(r.request_id for r in plan.decode_requests),
            new_tokens=new_tokens,
            completed_request_ids=completed,
            failed_request_ids=tuple(failed),
        )

    def run_until_idle(self, max_iterations: int = 100_000) -> dict[str, Request]:
        """Run until all admitted requests are terminal or the guard is hit."""
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer.")

        iterations = 0
        while self.scheduler.active_requests:
            if iterations >= max_iterations:
                raise TimeoutError("Continuous batching did not become idle within max_iterations.")
            result = self.run_iteration()
            iterations += 1
            if not result.prefill_request_ids and not result.decode_request_ids:
                raise RuntimeError("Scheduler has active requests but produced an empty iteration.")
        return dict(self._requests)

    def _run_prefill(self, requests: tuple[Request, ...]) -> tuple[dict[str, int], list[str]]:
        admitted: list[Request] = []
        failed: list[str] = []

        for request in requests:
            try:
                self.cache_manager.create_sequence(request.request_id)
                admitted.append(request)
            except Exception as exc:
                self.scheduler.fail(request.request_id, f"KV sequence allocation failed: {exc}")
                failed.append(request.request_id)

        if not admitted:
            return {}, failed

        batch = self.batch_builder.build_prefill(admitted)
        input_ids = batch.input_ids.to(self.device)
        attention_mask = batch.attention_mask.to(self.device)
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)

        adapter = BatchedPagedCacheAdapter(
            self.cache_manager,
            batch.request_ids,
            prompt_lengths=batch.prompt_lengths,
        )

        try:
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=adapter,
                    use_cache=True,
                )
                logits = outputs.logits[:, -1, :]
                next_tokens = torch.argmax(logits, dim=-1)
        except Exception as exc:
            adapter.abort_update()
            for request in admitted:
                self.scheduler.fail(request.request_id, f"Prefill execution failed: {exc}")
                self._release_cache_if_present(request.request_id)
                failed.append(request.request_id)
            return {}, failed

        generated: dict[str, int] = {}
        for row, request in enumerate(admitted):
            token_id = int(next_tokens[row].item())
            self.scheduler.complete_prefill(request.request_id)
            self.scheduler.complete_decode(
                request.request_id,
                token_id,
                eos_token_id=token_id if token_id in self.eos_token_ids else None,
            )
            generated[request.request_id] = token_id
            if request.is_terminal:
                self._release_cache_if_present(request.request_id)

        return generated, failed

    def _run_decode(self, requests: tuple[Request, ...]) -> tuple[dict[str, int], list[str]]:
        active: list[Request] = []
        failed: list[str] = []
        for request in requests:
            if request.request_id not in self.cache_manager.active_sequence_ids:
                self.scheduler.fail(request.request_id, "Paged KV sequence is missing before decode.")
                failed.append(request.request_id)
            else:
                active.append(request)

        if not active:
            return {}, failed

        batch = self.batch_builder.build_decode(active)
        lengths = [
            self.cache_manager.get_sequence_length(sequence_id)
            for sequence_id in batch.sequence_ids
        ]
        max_length = max(lengths)
        mask_rows = [
            [0] * (max_length - length) + [1] * (length + 1)
            for length in lengths
        ]
        attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=self.device)
        position_ids = torch.tensor(lengths, dtype=torch.long, device=self.device).reshape(-1, 1)
        input_ids = batch.input_ids.to(self.device)

        adapter = BatchedPagedCacheAdapter(
            self.cache_manager,
            batch.sequence_ids,
        )

        try:
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=adapter,
                    use_cache=True,
                )
                logits = outputs.logits[:, -1, :]
                next_tokens = torch.argmax(logits, dim=-1)
        except Exception as exc:
            adapter.abort_update()
            for request in active:
                self.scheduler.fail(request.request_id, f"Decode execution failed: {exc}")
                self._release_cache_if_present(request.request_id)
                failed.append(request.request_id)
            return {}, failed

        generated: dict[str, int] = {}
        for row, request in enumerate(active):
            token_id = int(next_tokens[row].item())
            self.scheduler.complete_decode(
                request.request_id,
                token_id,
                eos_token_id=token_id if token_id in self.eos_token_ids else None,
            )
            generated[request.request_id] = token_id
            if request.is_terminal:
                self._release_cache_if_present(request.request_id)

        return generated, failed

    def _release_cache_if_present(self, sequence_id: str) -> None:
        if sequence_id in self.cache_manager.active_sequence_ids:
            self.cache_manager.release_sequence(sequence_id)
