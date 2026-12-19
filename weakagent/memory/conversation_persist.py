"""非阻塞 conversation_message / tool_call 落库（后台线程 + 队列）。

调用方在入队前完成 message.id 等元数据赋值；JSON 序列化与 INSERT 在 worker 中执行，
避免拖慢 agent 事件循环上的 tool → think 链路。

环境变量：
- ``WEAKAGENT_CONVERSATION_PERSIST_DISABLED=1``：跳过落库。
- ``WEAKAGENT_CONVERSATION_PERSIST_SYNC=1``：强制同步写入（测试用）。
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from weakagent.utils.logger import get_logger

logger = get_logger(__name__)

_QUEUE_MAXSIZE = 10000
_SENTINEL = object()

_queue: "queue.Queue[Any]" = queue.Queue(maxsize=_QUEUE_MAXSIZE)
_worker: Optional[threading.Thread] = None
_worker_lock = threading.Lock()
_atexit_registered = False
_schema_ready: set[str] = set()
_schema_lock = threading.Lock()


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def is_enabled() -> bool:
    return not _env_flag("WEAKAGENT_CONVERSATION_PERSIST_DISABLED")


def use_sync_persist() -> bool:
    return _env_flag("WEAKAGENT_CONVERSATION_PERSIST_SYNC")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    except Exception:
        logger.debug("conversation persist: WAL pragma unavailable", exc_info=True)
    return conn


def mark_schema_ready(db_path: str) -> None:
    """Mark DB as initialized (call after ConversationMemory._init_db)."""
    with _schema_lock:
        _schema_ready.add(str(db_path))


def _extra_json(job: Dict[str, Any]) -> Optional[str]:
    raw = job.get("extra_json")
    if raw is not None:
        return raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    extra = job.get("extra")
    if extra is None:
        return None
    return json.dumps(extra, ensure_ascii=False)


def _ensure_schema(conn: sqlite3.Connection, db_path: str) -> None:
    with _schema_lock:
        if db_path in _schema_ready:
            return
    # Schema is normally created by ConversationMemory._init_db on the main thread.
    # Worker only marks ready after a successful ping.
    conn.execute("SELECT 1 FROM conversation_message LIMIT 1")
    with _schema_lock:
        _schema_ready.add(db_path)


def _apply_job(conn: sqlite3.Connection, job: Dict[str, Any]) -> None:
    """Execute one persisted message job (conversation_message + tool_call side effects)."""
    conn.execute(
        """
        INSERT INTO conversation_message(
            message_id, session_id, run_id, parent_id, parent_run_id,
            user_id, agent_type, agent_id, role, content, extra, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            job["message_id"],
            job.get("session_id"),
            job.get("message_run_id"),
            job.get("parent_id"),
            job.get("parent_run_id"),
            job.get("user_id"),
            job.get("agent_type"),
            job.get("agent_id"),
            job["role"],
            job.get("content"),
            _extra_json(job),
            job.get("created_at") or _utc_now_iso(),
        ),
    )

    tool_calls = job.get("tool_calls")
    message_id = job["message_id"]
    created_at = job.get("created_at") or _utc_now_iso()

    if tool_calls:
        for call in tool_calls:
            tc_id = call.get("id")
            fn = call.get("function") or {}
            tool_name = fn.get("name")
            tool_input = fn.get("arguments")
            conn.execute(
                """
                INSERT INTO tool_call(
                    tool_call_id, message_id, tool_name, tool_input, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(tool_call_id) DO UPDATE SET
                    message_id = excluded.message_id,
                    tool_name = excluded.tool_name,
                    tool_input = excluded.tool_input,
                    status = excluded.status
                """,
                (
                    tc_id,
                    message_id,
                    tool_name,
                    json.dumps(tool_input, ensure_ascii=False)
                    if isinstance(tool_input, (dict, list))
                    else str(tool_input) if tool_input is not None else None,
                    "running",
                    created_at,
                ),
            )

    if job.get("role") == "tool" and job.get("tool_call_id"):
        content = job.get("content") or ""
        tool_status = "failed" if content.startswith("Error") else "success"
        updated = conn.execute(
            """
            UPDATE tool_call
            SET tool_output = ?, status = ?
            WHERE tool_call_id = ?
            """,
            (content, tool_status, job["tool_call_id"]),
        )
        if updated.rowcount == 0:
            conn.execute(
                """
                INSERT INTO tool_call(
                    tool_call_id, message_id, tool_name, tool_output, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    job["tool_call_id"],
                    message_id,
                    job.get("tool_name"),
                    content,
                    tool_status,
                    created_at,
                ),
            )


def _worker_loop() -> None:
    connections: Dict[str, sqlite3.Connection] = {}
    try:
        while True:
            job = _queue.get()
            try:
                if job is _SENTINEL:
                    return
                if not isinstance(job, dict):
                    continue
                db_path = job.get("db_path")
                if not db_path:
                    continue
                conn = connections.get(db_path)
                if conn is None:
                    conn = _connect(db_path)
                    connections[db_path] = conn
                try:
                    _ensure_schema(conn, db_path)
                except sqlite3.OperationalError:
                    logger.warning(
                        "conversation persist: conversation_message table missing on %s",
                        db_path,
                    )
                    continue
                try:
                    _apply_job(conn, job)
                    conn.commit()
                except Exception:
                    logger.exception("conversation persist: failed to write message")
                    try:
                        conn.close()
                    except Exception:
                        pass
                    connections.pop(db_path, None)
            finally:
                _queue.task_done()
    finally:
        for conn in connections.values():
            try:
                conn.close()
            except Exception:
                pass


def _ensure_worker() -> None:
    global _worker, _atexit_registered
    if _worker is not None and _worker.is_alive():
        return
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(
                target=_worker_loop,
                name="weakagent-conversation-persist",
                daemon=True,
            )
            _worker.start()
            if not _atexit_registered:
                atexit.register(_shutdown)
                _atexit_registered = True


def enqueue_conversation_persist(job: Dict[str, Any]) -> None:
    """Queue a conversation persist job (non-blocking unless sync mode)."""
    if not is_enabled():
        return
    if use_sync_persist():
        _persist_sync(job)
        return
    try:
        _ensure_worker()
        _queue.put_nowait(job)
    except queue.Full:
        logger.warning("conversation persist queue full; dropping message %s", job.get("message_id"))
    except Exception:
        logger.exception("conversation persist: failed to enqueue")


def _persist_sync(job: Dict[str, Any]) -> None:
    db_path = job.get("db_path")
    if not db_path:
        return
    conn = _connect(db_path)
    try:
        _ensure_schema(conn, db_path)
        _apply_job(conn, job)
        conn.commit()
    except Exception:
        logger.exception("conversation persist: sync write failed")
    finally:
        conn.close()


def flush(timeout: float = 5.0) -> bool:
    """Wait for queued conversation writes to finish."""
    done = threading.Event()

    def _wait_join() -> None:
        _queue.join()
        done.set()

    waiter = threading.Thread(
        target=_wait_join, name="weakagent-conversation-persist-flush", daemon=True
    )
    waiter.start()
    return done.wait(timeout=max(0.0, timeout))


def _shutdown() -> None:
    try:
        flush(timeout=2.0)
        if _worker is not None and _worker.is_alive():
            try:
                _queue.put_nowait(_SENTINEL)
            except queue.Full:
                pass
            _worker.join(timeout=2.0)
    except Exception:
        pass


__all__ = [
    "enqueue_conversation_persist",
    "flush",
    "is_enabled",
    "mark_schema_ready",
    "use_sync_persist",
]