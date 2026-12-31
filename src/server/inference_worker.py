
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Lock, Thread, current_thread
from time import monotonic
from typing import Callable

from src.scheduler.request import Request


@dataclass
class _Command:
    operation: str
    future: Future
    request: Request | None = None
    request_id: str | None = None


class InferenceWorker:
    """
    Dedicated thread responsible for all ContinuousBatchingEngine access.

    Other threads communicate through a thread-safe command queue.
    All engine operations are executed by this worker thread.
    """

    def __init__(
        self,
        engine,
        on_iteration: Callable | None = None,
    ):
        if engine is None:
            raise ValueError("engine cannot be None.")

        if on_iteration is not None and not callable(on_iteration):
            raise TypeError("on_iteration must be callable.")

        self.engine = engine
        self.on_iteration = on_iteration

        self._commands: Queue[_Command] = Queue()
        self._thread: Thread | None = None

        self._lock = Lock()
        self._ready_event = Event()
        self._terminated_event = Event()

        self._state = "new"
        self._fatal_error: BaseException | None = None
        self._callback_error: Exception | None = None

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return (
                self._state == "running"
                and self._thread is not None
                and self._thread.is_alive()
            )

    @property
    def fatal_error(self) -> BaseException | None:
        with self._lock:
            return self._fatal_error

    @property
    def callback_error(self) -> Exception | None:
        with self._lock:
            return self._callback_error

    def start(self) -> None:
        with self._lock:
            if self._state != "new":
                raise RuntimeError(
                    "InferenceWorker can only be started once."
                )

            self._state = "running"

            self._thread = Thread(
                target=self._run,
                name="inference-worker",
                daemon=False,
            )

            try:
                self._thread.start()
            except BaseException as exc:
                self._fatal_error = exc
                self._state = "failed"
                self._terminated_event.set()
                raise

        self._ready_event.wait()

        if self.state != "running":
            raise RuntimeError(
                "Inference worker failed during startup."
            ) from self.fatal_error

    def submit(self, request: Request) -> Future:
        if not isinstance(request, Request):
            raise TypeError("request must be a Request instance.")

        return self._send(
            _Command(
                operation="submit",
                request=request,
                future=Future(),
            )
        )

    def cancel(self, request_id: str) -> Future:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a non-empty string.")

        return self._send(
            _Command(
                operation="cancel",
                request_id=request_id,
                future=Future(),
            )
        )

    def _send(self, command: _Command) -> Future:
        # State check and enqueue must be atomic with respect to shutdown.
        with self._lock:
            if self._state == "failed":
                raise RuntimeError(
                    "Inference worker failed."
                ) from self._fatal_error

            if self._state != "running":
                raise RuntimeError(
                    f"Inference worker is not accepting commands "
                    f"(state={self._state})."
                )

            self._commands.put(command)

        return command.future

    def stop(self, timeout: float | None = None) -> None:
        if timeout is not None and timeout < 0:
            raise ValueError("timeout cannot be negative.")

        if current_thread() is self._thread:
            raise RuntimeError(
                "Inference worker cannot stop itself."
            )

        deadline = None if timeout is None else monotonic() + timeout

        with self._lock:
            if self._state in ("new", "stopped"):
                return

            if self._state == "failed":
                raise RuntimeError(
                    "Inference worker failed."
                ) from self._fatal_error

            if self._state == "running":
                # Reject new commands immediately.
                self._state = "stopping"

                # Shutdown is ordered after all previously accepted commands.
                self._commands.put(
                    _Command(
                        operation="shutdown",
                        future=Future(),
                    )
                )

        remaining = (
            None if deadline is None
            else max(0.0, deadline - monotonic())
        )

        if not self._terminated_event.wait(timeout=remaining):
            raise TimeoutError(
                "Inference worker did not finish draining in time."
            )

        if self._thread is not None:
            remaining = (
                None if deadline is None
                else max(0.0, deadline - monotonic())
            )
            self._thread.join(timeout=remaining)

        if self.fatal_error is not None:
            raise RuntimeError(
                "Inference worker terminated after an error."
            ) from self.fatal_error

    def _process_command(self, command: _Command) -> None:
        try:
            if command.operation == "submit":
                result = self.engine.submit(command.request)

            elif command.operation == "cancel":
                result = self.engine.cancel(command.request_id)

            else:
                raise ValueError(
                    f"Unknown worker operation: {command.operation}"
                )

            if not command.future.done():
                command.future.set_result(result)

        except Exception as exc:
            if not command.future.done():
                command.future.set_exception(exc)

    def _process_available_commands(self) -> bool:
        """
        Process queued commands.

        Returns True if shutdown has been requested.
        """
        draining = False

        while True:
            try:
                command = self._commands.get_nowait()
            except Empty:
                break

            if command.operation == "shutdown":
                draining = True
            else:
                self._process_command(command)

        return draining

    def _notify_iteration(self, result) -> None:
        if self.on_iteration is None:
            return

        try:
            self.on_iteration(result)
        except Exception as exc:
            # A notification callback must not crash inference.
            with self._lock:
                self._callback_error = exc

    def _reject_pending_commands(self, error: BaseException) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except Empty:
                return

            if not command.future.done():
                command.future.set_exception(
                    RuntimeError(
                        "Inference worker terminated before "
                        "processing this command."
                    )
                )

    def _run(self) -> None:
        draining = False

        self._ready_event.set()

        try:
            while True:
                if self._process_available_commands():
                    draining = True

                active = self.engine.scheduler.active_requests

                if draining and active == 0:
                    break

                if active == 0:
                    # Sleep until a new command arrives.
                    command = self._commands.get()

                    if command.operation == "shutdown":
                        draining = True
                    else:
                        self._process_command(command)

                    continue

                result = self.engine.run_iteration()
                self._notify_iteration(result)

        except BaseException as exc:
            with self._lock:
                self._fatal_error = exc
                self._state = "failed"

            self._reject_pending_commands(exc)

        finally:
            with self._lock:
                if self._state != "failed":
                    self._state = "stopped"

            self._terminated_event.set()
