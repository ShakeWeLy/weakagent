"""Input adapters for agent runtime loops (CLI / API / voice)."""

from __future__ import annotations

import asyncio
import sys
from abc import ABC, abstractmethod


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


def _cli_readline(prompt: str = "You> ") -> str:
    """Blocking stdin read that does not rely on locale-bound ``input()`` decoding."""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    # Binary readline keeps decoding under our control.
    raw = sys.stdin.buffer.readline()
    if raw == b"":
        # EOF (Ctrl+D) — treat as quit so the loop can exit cleanly.
        return "exit"
    return _decode_stdin_line(raw)


class BaseInputSource(ABC):
    @abstractmethod
    async def read(self) -> str:
        pass


class CLIInput(BaseInputSource):
    """Interactive terminal input with encoding-tolerant stdin decoding."""

    def __init__(self, prompt: str = "You> ") -> None:
        self.prompt = prompt

    async def read(self) -> str:
        # readline is blocking; offload so the event loop keeps ticking.
        return await asyncio.to_thread(_cli_readline, self.prompt)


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
