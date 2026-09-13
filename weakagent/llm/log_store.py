"""非阻塞的 LLM 调用记录器（SQLite）。

把每次 LLM 请求的 **输入 messages** 与 **模型返回内容** 写入 SQLite 表
``llm_call_log``。

调用方路径只做轻量快照 + ``put_nowait``；JSON 序列化与 INSERT
均在后台守护线程中执行，避免拖慢 asyncio 事件循环。队列满时丢弃并告警。

可通过环境变量覆盖行为：

- ``WEAKAGENT_LLM_LOG_DISABLED=1``：整体关闭记录。
- ``WEAKAGENT_LLM_LOG_DB=/abs/or/rel/path.sqlite3``：指定落库文件，
  相对路径相对项目根解析（默认与 ``[conversation]`` 共用 ``weakagent.sqlite3``）。
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from weakagent.config.settings import config
from weakagent.utils.logger import get_logger

logger = get_logger(__name__)

_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS llm_call_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT,
    config_name TEXT,
    model TEXT,
    caller TEXT,
    stream INTEGER DEFAULT 0,
    input_messages TEXT,
    output_content TEXT,
    reasoning_content TEXT,
    tool_calls TEXT,
    input_tokens INTEGER,
    completion_tokens INTEGER,
    duration_ms REAL,
    error TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""

_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_llm_call_log_created_at "
    "ON llm_call_log(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_llm_call_log_model "
    "ON llm_call_log(model)",
)

_INSERT_SQL = """
INSERT INTO llm_call_log(
    call_id, config_name, model, caller, stream,
    input_messages, output_content, reasoning_content, tool_calls,
    input_tokens, completion_tokens, duration_ms, error, created_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_QUEUE_MAXSIZE = 10000
_SENTINEL = object()

_queue: "queue.Queue[Any]" = queue.Queue(maxsize=_QUEUE_MAXSIZE)
_worker: Optional[threading.Thread] = None
_worker_lock = threading.Lock()
_atexit_registered = False
_enabled = True


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def set_enabled(enabled: bool) -> None:
    """运行时开关（默认开启）。"""
    global _enabled
    _enabled = bool(enabled)


def is_enabled() -> bool:
    return _enabled and not _env_flag("WEAKAGENT_LLM_LOG_DISABLED")


def _resolve_db_path() -> str:
    override = os.environ.get("WEAKAGENT_LLM_LOG_DB")
    if override:
        return str(config.resolve_path(override))
    # 默认与 conversation 记忆共库，表名独立。
    return str(config.resolve_db_path("weakagent.sqlite3", sections=("conversation",)))


def _connect() -> sqlite3.Connection:
    """打开 SQLite；开启 WAL 降低与 conversation 共库时的写锁冲突。"""
    path = _resolve_db_path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    except Exception:
        logger.debug("LLM log store: WAL pragma unavailable", exc_info=True)
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(_TABLE_SQL)
    for sql in _INDEX_SQL:
        conn.execute(sql)
    conn.commit()


def _json_dumps(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        try:
            return json.dumps(str(value), ensure_ascii=False)
        except Exception:
            return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _shallow_snapshot(value: Any) -> Any:
    """入队前做浅拷贝，降低调用方事后改写 list/dict 导致错记的风险。"""
    if isinstance(value, list):
        return [dict(item) if isinstance(item, dict) else item for item in value]
    if isinstance(value, dict):
        return dict(value)
    return value


def _prepare_row(record: Dict[str, Any]) -> tuple:
    """在 worker 线程中完成序列化，避免占用调用方事件循环。"""
    output = record.get("output_content")
    if output is not None and not isinstance(output, str):
        output = _json_dumps(output)

    return (
        record.get("call_id"),
        record.get("config_name"),
        record.get("model"),
        record.get("caller"),
        1 if record.get("stream") else 0,
        _json_dumps(record.get("input_messages")),
        output,
        record.get("reasoning_content"),
        _json_dumps(record.get("tool_calls")),
        record.get("input_tokens"),
        record.get("completion_tokens"),
        record.get("duration_ms"),
        record.get("error"),
        record.get("created_at") or _utc_now_iso(),
    )


def _worker_loop() -> None:
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _connect()
        _ensure_schema(conn)
    except Exception:
        logger.exception("LLM log store: failed to initialise database")

    while True:
        record = _queue.get()
        try:
            if record is _SENTINEL:
                return
            if conn is None:
                try:
                    conn = _connect()
                    _ensure_schema(conn)
                except Exception:
                    logger.exception("LLM log store: reconnect failed; dropping record")
                    continue
            try:
                conn.execute(_INSERT_SQL, _prepare_row(record))
                conn.commit()
            except Exception:
                logger.exception("LLM log store: failed to persist LLM call")
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
        finally:
            _queue.task_done()


def _ensure_worker() -> None:
    global _worker, _atexit_registered
    if _worker is not None and _worker.is_alive():
        return
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(
                target=_worker_loop,
                name="weakagent-llm-log",
                daemon=True,
            )
            _worker.start()
            if not _atexit_registered:
                atexit.register(_shutdown)
                _atexit_registered = True


def log_llm_call(
    input_messages: Any = None,
    output_content: Any = None,
    *,
    model: Optional[str] = None,
    config_name: Optional[str] = None,
    caller: Optional[str] = None,
    stream: bool = False,
    reasoning_content: Optional[str] = None,
    tool_calls: Any = None,
    input_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    duration_ms: Optional[float] = None,
    error: Optional[str] = None,
) -> None:
    """非阻塞地记录一次 LLM 调用（输入 messages + 返回内容）。

    Args:
        input_messages: 本轮发给模型的 messages（任意可 JSON 化结构）。
        output_content: 模型返回正文；非 str 时在 worker 内 JSON 化。
        model / config_name / caller: 调用元信息。
        stream: 是否流式请求。
        reasoning_content / tool_calls: 可选扩展字段。
        input_tokens / completion_tokens / duration_ms: 用量与耗时。
        error: 失败时的错误摘要；成功路径传 None。

    Returns:
        None. 入队失败或禁用时静默返回，不影响主请求。
    """
    if not is_enabled():
        return

    # 只做元数据组装与浅拷贝；重活留给 worker。
    record: Dict[str, Any] = {
        "call_id": f"llm_{uuid.uuid4().hex[:16]}",
        "config_name": config_name,
        "model": model,
        "caller": caller,
        "stream": bool(stream),
        "input_messages": _shallow_snapshot(input_messages),
        "output_content": output_content,
        "reasoning_content": reasoning_content,
        "tool_calls": _shallow_snapshot(tool_calls),
        "input_tokens": input_tokens,
        "completion_tokens": completion_tokens,
        "duration_ms": duration_ms,
        "error": error,
        "created_at": _utc_now_iso(),
    }
    try:
        _ensure_worker()
        _queue.put_nowait(record)
    except queue.Full:
        logger.warning("LLM log store queue full; dropping LLM call log record")
    except Exception:
        logger.exception("LLM log store: failed to enqueue LLM call log")


def flush(timeout: float = 5.0) -> bool:
    """等待已入队记录被 worker 处理完（含 INSERT）。

    Args:
        timeout: 最长等待秒数。

    Returns:
        True 表示在超时前 ``queue.join`` 完成；False 表示超时。
    """
    done = threading.Event()

    def _wait_join() -> None:
        _queue.join()
        done.set()

    waiter = threading.Thread(target=_wait_join, name="weakagent-llm-log-flush", daemon=True)
    waiter.start()
    return done.wait(timeout=max(0.0, timeout))


def _shutdown() -> None:
    """进程退出时尽力冲刷队列并停止 worker。"""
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
    "log_llm_call",
    "flush",
    "set_enabled",
    "is_enabled",
]
