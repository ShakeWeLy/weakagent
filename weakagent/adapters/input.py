"""Input adapters for agent runtime loops (CLI / API / voice)."""

from __future__ import annotations

import asyncio
import select
import sys
from abc import ABC, abstractmethod
from typing import Optional


def _decode_stdin_line(raw: bytes) -> str:
    """Decode a terminal line with fallbacks for mixed locale encodings.

    Linux SSH/HPC shells often send GBK/GB18030 while Python stdin expects UTF-8,
    which raises UnicodeDecodeError inside builtin ``input()``.
    """
    if not raw:
        return ""
    for enc in ("utf-8", "gb18030", "gbk", "cp936", "latin-1"):
        try:
            return raw.decode(enc).rstrip("\r\n")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").rstrip("\r\n")


def _stdin_line_ready(timeout: float = 0.2) -> bool:
    """Return True if stdin has a full line ready (or EOF), else wait up to timeout."""
    if not sys.stdin or not hasattr(sys.stdin, "fileno"):
        return True
    try:
        fd = sys.stdin.fileno()
    except Exception:
        return True
    try:
        ready, _, _ = select.select([fd], [], [], timeout)
        return bool(ready)
    except (ValueError, OSError):
        # Non-selectable stdin (e.g. some Windows consoles) — fall back to blocking.
        return True


class BaseInputSource(ABC):
    @abstractmethod
    async def read(self) -> str:
        pass


class CLIInput(BaseInputSource):
    """Interactive terminal input with encoding-tolerant, interruptible stdin reads.

    Args:
        prompt: Prompt printed before each read.
        interrupt_event: Optional event set by SIGINT handler while idle; when set,
            ``read()`` returns ``""`` so the loop can re-prompt without exiting.
    """

    def __init__(
        self,
        prompt: str = "You> ",
        interrupt_event: Optional[asyncio.Event] = None,
    ) -> None:
        self.prompt = prompt
        self.interrupt_event = interrupt_event

    async def read(self) -> str:
        """Read one line; empty string means soft-interrupt / ignore and re-prompt."""
        sys.stdout.write(self.prompt)
        sys.stdout.flush()
        if self.interrupt_event is not None:
            self.interrupt_event.clear()

        while True:
            if self.interrupt_event is not None and self.interrupt_event.is_set():
                self.interrupt_event.clear()
                sys.stdout.write("\n")
                sys.stdout.flush()
                return ""

            ready = await asyncio.to_thread(_stdin_line_ready, 0.2)
            if not ready:
                # Yield to the event loop so SIGINT handlers can run.
                await asyncio.sleep(0)
                continue

            raw = await asyncio.to_thread(sys.stdin.buffer.readline)
            if raw == b"":
                # EOF (Ctrl+D) — treat as quit so the loop can exit cleanly.
                return "exit"
            return _decode_stdin_line(raw)


class VoiceInput(BaseInputSource):
    def __init__(self, asr_service):
        self.asr = asr_service

    async def read(self) -> str:
        raise NotImplementedError("VoiceInput is not implemented yet")


class APIInput(BaseInputSource):
    def __init__(self, queue: asyncio.Queue[str]):
        self.queue = queue

    async def read(self) -> str:
        return await self.queue.get()
