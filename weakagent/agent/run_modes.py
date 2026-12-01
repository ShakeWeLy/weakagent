"""Agent execution modes: sync, background, interactive, and queue."""

from __future__ import annotations

import asyncio
import signal
import sys
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Iterator, Optional

from weakagent.adapters.input import BaseInputSource, CLIInput
from weakagent.adapters.output import BaseOutputSource, CLIOutput
from weakagent.schemas.agent import AgentState
from weakagent.utils.logger import logger
from weakagent.utils.run_errors import format_run_error, is_recovery_request

if TYPE_CHECKING:
    from weakagent.agent.runtime import AgentRuntime


@contextmanager
def _sigint_handler(handler: Callable[[], None]) -> Iterator[None]:
    """Install a Ctrl+C handler that cancels the current turn, not the process.

    Prefers ``loop.add_signal_handler`` (Unix). Falls back to ``signal.signal``
    where asyncio signal handlers are unavailable (e.g. main-thread Windows).
    """
    loop = asyncio.get_running_loop()
    previous = signal.getsignal(signal.SIGINT)
    used_asyncio_handler = False

    def _wrapped() -> None:
        try:
            handler()
        except Exception:
            logger.exception("SIGINT handler failed")

    try:
        try:
            loop.add_signal_handler(signal.SIGINT, _wrapped)
            used_asyncio_handler = True
        except (NotImplementedError, RuntimeError, ValueError):
            # Windows / non-main thread: use stdlib signal hook.
            def _sync_handler(signum, frame) -> None:  # noqa: ARG001
                loop.call_soon_threadsafe(_wrapped)

            signal.signal(signal.SIGINT, _sync_handler)
        yield
    finally:
        if used_asyncio_handler:
            try:
                loop.remove_signal_handler(signal.SIGINT)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        try:
            signal.signal(signal.SIGINT, previous)
        except Exception:
            pass


class AgentRunMixin:
    """Mixin providing run / loop / queue execution on :class:`AgentRuntime`.

    Expects the host class to expose registry access (``get``, ``get_meta``),
    session helpers (``_prepare_runtime_session``, ``_finalize_*``),
    ``cleanup``, and queue fields (``request_queue``, ``result_queue``, ``_loop``).
    """

    def _reset_agent_run_state(self: AgentRuntime, agent_id: str) -> None:
        """Return agent to IDLE so the next loop turn can start fresh."""
        meta = self.get_meta(agent_id)
        agent = meta.agent
        agent.state = AgentState.IDLE
        agent.current_step = 0
        agent.awaiting_human = False

    async def _run_agent_turn(
        self: AgentRuntime,
        agent_id: str,
        request: str,
        *,
        emit_output: bool = True,
        output_source: Optional[BaseOutputSource] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        """Run one agent turn; on failure schedule recovery as the next request."""
        out = output_source
        try:
            agent = self.get(agent_id)
            result = await agent.run(request=request)
            recovery = agent.pop_recovery_request()
            if emit_output and out and result:
                out.dispatch(result)
            return result, recovery
        except Exception as exc:
            err = format_run_error(exc)
            logger.exception("Agent run failed agent_id=%s: %s", agent_id, err)
            self._reset_agent_run_state(agent_id)
            agent = self.get(agent_id)
            agent.schedule_recovery_request(err)
            recovery = agent.pop_recovery_request()
            if emit_output and out:
                if recovery:
                    out.dispatch(f"[error] {err}")
                else:
                    out.dispatch(
                        f"[error] {err}\n(auto-recovery limit reached — fix manually, then continue at You>)"
                    )
            return None, recovery

    # =============== synchronous mode ===============
    async def run(
        self: AgentRuntime,
        agent_id: str,
        request: Optional[str] = None,
        *,
        input_source: Optional[BaseInputSource] = None,
        output_source: Optional[BaseOutputSource] = None,
        emit_output: bool = True,
        load_session_id: Optional[str] = None,
        load_last_session: bool = False,
        last_session_messages: int = 10,
    ) -> str:
        """Run an agent synchronously (await until completion).

        Args:
            load_session_id: Resume this session id (preferred for Web Chat).
            load_last_session: CLI helper — load the *previous* session for agent.
            last_session_messages: Cap when hydrating (0 / negative = all).
        """
        self._prepare_runtime_session(
            agent_id,
            load_session_id=load_session_id,
            load_last_session=load_last_session,
            last_session_messages=last_session_messages,
        )
        inp = input_source or CLIInput()
        out = output_source or CLIOutput()
        agent = self.get(agent_id)
        if request:
            logger.debug(f"User request: {request}")
        else:
            request = await inp.read()
            logger.debug(f"User request: {request}")
        if not (request or "").strip():
            return ""
        result = await agent.run(request=request)
        if emit_output and result:
            out.dispatch(result)
        return result

    # =============== background mode ===============
    def run_in_background(
        self: AgentRuntime,
        agent_id: str,
        request: Optional[str] = None,
        *,
        input_source: Optional[BaseInputSource] = None,
        output_source: Optional[BaseOutputSource] = None,
        emit_output: bool = False,
        load_session_id: Optional[str] = None,
        load_last_session: bool = False,
        last_session_messages: int = 10,
    ) -> asyncio.Task[str]:
        """Schedule ``run()`` on the event loop and return its Task.

        Prefer passing ``request`` explicitly. If omitted, ``run()`` falls back to
        ``input_source`` (default CLI) inside the background task — rarely desirable
        for CLI; use ``APIInput`` or a pre-filled request instead.
        """
        meta = self.get_meta(agent_id)
        if meta.task and not meta.task.done():
            raise RuntimeError(f"agent already running: {agent_id}")

        async def _runner() -> str:
            return await self.run(
                agent_id,
                request=request,
                input_source=input_source,
                output_source=output_source,
                emit_output=emit_output,
                load_session_id=load_session_id,
                load_last_session=load_last_session,
                last_session_messages=last_session_messages,
            )

        task: asyncio.Task[str] = asyncio.create_task(
            _runner(), name=f"bg-run-{agent_id}"
        )
        meta.task = task

        def _clear_task_ref(t: asyncio.Task[str]) -> None:
            if meta.task is t:
                meta.task = None

        task.add_done_callback(_clear_task_ref)
        return task

    # =============== interactive mode ===============
    async def run_loop(
        self: AgentRuntime,
        agent_id: str,
        request: Optional[str] = None,
        *,
        input_source: Optional[BaseInputSource] = None,
        output_source: Optional[BaseOutputSource] = None,
        load_session_id: Optional[str] = None,
        load_last_session: bool = True,
        last_session_messages: int = 10,
    ):
        """Interactive loop: read via input_source until exit/quit/q.

        Ctrl+C behavior:
        - During an agent turn: cancel that turn only, then return to the prompt.
        - At the prompt: soft-interrupt (re-prompt). Twice within 1.5s exits the loop.
        """
        self._prepare_runtime_session(
            agent_id,
            load_session_id=load_session_id,
            load_last_session=load_last_session,
            last_session_messages=last_session_messages,
        )
        idle_interrupt = asyncio.Event()
        # Wire interrupt event into CLIInput when caller did not supply a custom source.
        if input_source is None:
            inp: BaseInputSource = CLIInput(interrupt_event=idle_interrupt)
        else:
            inp = input_source
            if isinstance(inp, CLIInput) and inp.interrupt_event is None:
                inp.interrupt_event = idle_interrupt
        out = output_source or CLIOutput()
        pending: Optional[str] = request
        current_turn: Optional[asyncio.Task] = None
        last_idle_interrupt_at = 0.0
        pending_exit = asyncio.Event()

        def _on_sigint() -> None:
            nonlocal last_idle_interrupt_at
            turn = current_turn
            if turn is not None and not turn.done():
                turn.cancel()
                sys.stdout.write("\n[interrupted] cancelling current request...\n")
                sys.stdout.flush()
                return
            now = time.monotonic()
            if now - last_idle_interrupt_at < 1.5:
                # Second Ctrl+C at prompt → exit the interactive loop.
                idle_interrupt.set()
                pending_exit.set()
                sys.stdout.write("\n(exiting)\n")
                sys.stdout.flush()
                return
            last_idle_interrupt_at = now
            idle_interrupt.set()
            sys.stdout.write(
                "\n(interrupted — press Ctrl+C again to exit, or type exit)\n"
            )
            sys.stdout.flush()

        with _sigint_handler(_on_sigint):
            try:
                while True:
                    if pending_exit.is_set():
                        break
                    if pending is not None:
                        current = pending
                        pending = None
                    else:
                        try:
                            current = await inp.read()
                        except UnicodeDecodeError as exc:
                            # Bad terminal encoding should not tear down the whole loop.
                            logger.warning("Ignoring unreadable CLI input: %s", exc)
                            if hasattr(out, "dispatch"):
                                out.dispatch(
                                    "[warn] input encoding error — please retype "
                                    "(prefer UTF-8 terminal / export LANG=en_US.UTF-8)"
                                )
                            continue
                        if pending_exit.is_set():
                            break
                    logger.debug(f"User request: {current}")

                    if not (current or "").strip():
                        continue
                    if current.lower() in {"exit", "quit", "q"}:
                        break
                    if not is_recovery_request(current):
                        self.get(agent_id).reset_recovery_budget()

                    current_turn = asyncio.create_task(
                        self._run_agent_turn(
                            agent_id,
                            current,
                            emit_output=True,
                            output_source=out,
                        ),
                        name=f"turn-{agent_id}",
                    )
                    try:
                        _, recovery = await current_turn
                    except asyncio.CancelledError:
                        # Distinguish turn cancel (Ctrl+C) from whole-loop cancel.
                        if current_turn.cancelled():
                            self._reset_agent_run_state(agent_id)
                            out.dispatch(
                                "[interrupted] current request cancelled — back at You>"
                            )
                            recovery = None
                        else:
                            raise
                    finally:
                        current_turn = None

                    if recovery:
                        logger.info(
                            "Scheduling recovery turn for agent_id=%s (len=%s)",
                            agent_id,
                            len(recovery),
                        )
                        pending = recovery
            finally:
                await self._finalize_runtime_session(agent_id)
                await self._finalize_long_memory(agent_id)
                await self.cleanup(agent_id)
                logger.info("Cleanup complete.")

    # =============== queue mode ===============
    # Producer: put_request() at any time (main thread, scheduler, stdin, HTTP, ...).
    # Consumer: start_queue_loop() runs a long-lived task that processes one request
    # at a time, pushes the result, then drains any backlog before blocking again.
    def run_queue_loop(
        self: AgentRuntime,
        agent_id: str,
        *,
        load_session_id: Optional[str] = None,
        load_last_session: bool = False,
        last_session_messages: int = 10,
    ) -> asyncio.Task:
        """Start the queue consumer in the background if not already running."""
        meta = self.get_meta(agent_id)
        if meta.queue_task and not meta.queue_task.done():
            return meta.queue_task
        meta.queue_task = asyncio.create_task(
            self.run_loop_async(
                agent_id,
                load_session_id=load_session_id,
                load_last_session=load_last_session,
                last_session_messages=last_session_messages,
            ),
            name=f"queue-loop-{agent_id}",
        )
        logger.info("Queue loop started for agent_id=%s", agent_id)
        return meta.queue_task

    def put_request(self: AgentRuntime, request: str) -> None:
        """Enqueue one request (thread-safe). Ignores blank strings."""
        text = (request or "").strip()
        if not text:
            return
        loop = self._loop
        if loop is None:
            self.request_queue.put_nowait(text)
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self.request_queue.put_nowait(text)
        else:
            asyncio.run_coroutine_threadsafe(self.request_queue.put(text), loop)

    async def get_result(self: AgentRuntime) -> str:
        """Await the next result (FIFO, one per processed request)."""
        return await self.result_queue.get()

    def start_queue_loop(
        self: AgentRuntime,
        agent_id: str,
        *,
        load_session_id: Optional[str] = None,
        load_last_session: bool = False,
        last_session_messages: int = 10,
    ) -> asyncio.Task:
        """Start the queue consumer in the background if not already running."""
        return self.run_queue_loop(
            agent_id,
            load_session_id=load_session_id,
            load_last_session=load_last_session,
            last_session_messages=last_session_messages,
        )

    async def stop_queue_loop(self: AgentRuntime, agent_id: str) -> None:
        """Stop the queue consumer by enqueueing exit and awaiting its task."""
        meta = self.get_meta(agent_id)
        if not meta.queue_task or meta.queue_task.done():
            return
        self.put_request("exit")
        try:
            await meta.queue_task
        except asyncio.CancelledError:
            pass
        meta.queue_task = None

    def is_queue_loop_running(self: AgentRuntime, agent_id: str) -> bool:
        meta = self.get_meta(agent_id)
        return meta.queue_task is not None and not meta.queue_task.done()

    async def _process_one_request(
        self: AgentRuntime,
        agent_id: str,
        request: str,
    ) -> str:
        """Run a single queued request and return the agent output."""
        meta = self.get_meta(agent_id)
        meta.agent.current_step = 0
        meta.agent.state = AgentState.IDLE
        result, recovery = await self._run_agent_turn(
            agent_id,
            request,
            emit_output=False,
        )
        if recovery:
            self.put_request(recovery)
        if result is not None:
            return result
        return recovery or "[error] agent run failed"

    async def run_loop_async(
        self: AgentRuntime,
        agent_id: str,
        *,
        load_session_id: Optional[str] = None,
        load_last_session: bool = False,
        last_session_messages: int = 10,
    ) -> None:
        """Consume request_queue: one request -> one run -> one result; drain backlog."""
        self._prepare_runtime_session(
            agent_id,
            load_session_id=load_session_id,
            load_last_session=load_last_session,
            last_session_messages=last_session_messages,
        )
        try:
            while True:
                request = await self.request_queue.get()
                while request is not None:
                    if request.lower() in {"exit", "quit", "q"}:
                        return
                    logger.info("Queue processing request (len=%s)", len(request))
                    result = await self._process_one_request(
                        agent_id,
                        request,
                    )
                    await self.result_queue.put(result)
                    try:
                        request = self.request_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        request = None
        finally:
            await self._finalize_runtime_session(agent_id)
            await self._finalize_long_memory(agent_id)
            try:
                meta = self.get_meta(agent_id)
                meta.queue_task = None
            except KeyError:
                pass
            logger.info("run_loop_async finished for agent_id=%s", agent_id)

    async def cancel(self: AgentRuntime, agent_id: str) -> bool:
        """Cancel background task of an agent if running."""
        meta = self.get_meta(agent_id)
        if not meta.task or meta.task.done():
            return False

        meta.task.cancel()
        try:
            await meta.task
        except asyncio.CancelledError:
            logger.info(f"Cancelled agent task: {agent_id}")
        except Exception as exc:
            logger.warning(f"Agent task ended with error after cancel: {exc}")
        finally:
            meta.task = None
        return True
