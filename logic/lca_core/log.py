# -*- coding: utf-8 -*-
"""统一结构化日志：所有服务进程共用一个入口。

为什么不用 print
----------------
现有代码里 Web 有一份自写的 `_log()`，CLI / 评测 / LAW_RAG / MCP 全靠 `print`。
它们格式不同、没有级别、进程一停就没了，而且**不带 trace_id**——出事的时候
日志和 trace 两边都有一半线索，却没法互查。

这里的做法
----------
* 标准库 `logging`，JSON Lines 落盘，一行一条，能被任何采集器直接吃；
* 每条日志自动带上 `trace_id / session_id / turn_id`，从 trace 的 ContextVar 取，
  业务代码不用传参（和埋点用的是同一套隐式上下文）；
* 写盘前过 `lca_core.redact`，和 trace / memory 的脱敏口径一致；
* `RotatingFileHandler` 按大小轮转，目录与级别都可配；
* 日志设施怎样失败都不打断业务：目录建不了就只留控制台，格式化异常被吞掉。

配置
----
    LCA_LOG_LEVEL   DEBUG/INFO/WARNING/ERROR，默认 INFO
    LCA_LOG_DIR     日志目录，默认 <repo>/.data/logs
    LCA_LOG_MAX_MB  单文件大小上限，默认 10
    LCA_LOG_CONSOLE  0 关闭 stderr 控制台输出，默认开

用法
----
    from lca_core import log
    LOG = log.get_logger("web")
    log.event(LOG, log.INFO, "turn.start", session="u1", chars=12)
    log.event(LOG, log.ERROR, "turn.error", "调用失败", exc_info=True, session="u1")
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from .redact import redact, redact_obj

__all__ = ["get_logger", "event", "configure", "reset", "log_dir",
           "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

DEBUG = logging.DEBUG
INFO = logging.INFO
WARNING = logging.WARNING
ERROR = logging.ERROR
CRITICAL = logging.CRITICAL

_NAME = "lca"
_lock = threading.Lock()
_configured = False

# 这些字段在 LogRecord 上有专门位置，不能塞进 extra（logging 会抛 KeyError）
_RESERVED = {"name", "msg", "args", "levelname", "levelno", "pathname", "filename",
             "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
             "created", "msecs", "relativeCreated", "thread", "threadName",
             "processName", "process", "message", "asctime"}


def log_dir() -> Path:
    p = os.environ.get("LCA_LOG_DIR")
    return Path(p) if p else Path(__file__).resolve().parents[1] / ".data" / "logs"


def _level() -> int:
    raw = str(os.environ.get("LCA_LOG_LEVEL") or "INFO").upper()
    value = getattr(logging, raw, None)
    return value if isinstance(value, int) else INFO


class _ContextFilter(logging.Filter):
    """把当前 trace 的关联 id 补到每条记录上。

    只对 handler 生效：子 logger（如 lca.web）的记录会冒泡到父 logger 的 handler，
    挂在 logger 上的 filter 对子 logger 无效，挂在 handler 上才可靠。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        tr = None
        try:
            from .trace import current
            tr = current()
        except Exception:                       # noqa: BLE001  日志不能打断业务
            pass
        for key in ("trace_id", "session_id", "turn_id"):
            if not getattr(record, key, ""):
                setattr(record, key, str(getattr(tr, key, "") or "") if tr else "")
        if not hasattr(record, "event"):
            record.event = "message"
        if not hasattr(record, "attrs"):
            record.attrs = {}
        return True


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        try:
            payload: dict[str, Any] = {
                "ts": datetime.fromtimestamp(record.created).isoformat(timespec="milliseconds"),
                "level": record.levelname,
                "logger": record.name,
                "event": str(getattr(record, "event", "message")),
                "message": redact(str(record.getMessage())),
            }
            for key in ("trace_id", "session_id", "turn_id"):
                value = str(getattr(record, key, "") or "")
                if value:
                    payload[key] = value
            attrs = getattr(record, "attrs", None)
            if isinstance(attrs, dict) and attrs:
                payload["attrs"] = redact_obj(attrs)
            if record.exc_info:
                stack = self.formatException(record.exc_info) or ""
                payload["stack"] = redact(stack)
                payload["error"] = (stack.strip().splitlines() or [""])[-1]
            return json.dumps(payload, ensure_ascii=False)
        except Exception:                       # noqa: BLE001  格式化失败不能影响业务
            return json.dumps({"level": "ERROR", "event": "log.format_failed"},
                              ensure_ascii=False)


class _ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        try:
            tid = str(getattr(record, "trace_id", "") or "")
            tail = f" [{tid}]" if tid else ""
            return f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} " \
                   f"{record.name}: {record.getMessage()}{tail}"
        except Exception:                       # noqa: BLE001
            return str(record.getMessage())


def configure(*, force: bool = False, directory: str | Path | None = None,
              level: int | None = None, console: bool | None = None) -> logging.Logger:
    """配置 `lca` 这棵 logger 树。重复调用是空操作，`force=True` 才重建。"""
    global _configured
    with _lock:
        logger = logging.getLogger(_NAME)
        if _configured and not force:
            return logger
        for h in list(logger.handlers):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:                   # noqa: BLE001
                pass
        logger.setLevel(level if isinstance(level, int) else _level())
        logger.propagate = False
        flt = _ContextFilter()

        want_console = _console_enabled() if console is None else bool(console)
        if want_console:
            sh = logging.StreamHandler(sys.stderr)
            sh.setFormatter(_ConsoleFormatter())
            sh.addFilter(flt)
            logger.addHandler(sh)

        root = Path(directory) if directory is not None else log_dir()
        try:
            root.mkdir(parents=True, exist_ok=True)
            cap = max(1, int(os.environ.get("LCA_LOG_MAX_MB") or 10)) << 20
            fh = logging.handlers.RotatingFileHandler(
                root / "lca.log", maxBytes=cap, backupCount=5, encoding="utf-8")
            fh.setFormatter(_JsonFormatter())
            fh.addFilter(flt)
            logger.addHandler(fh)
        except (OSError, ValueError):           # 只读盘上也能跑，只是不落盘
            pass

        logging.raiseExceptions = False         # handler 出错不要往 stderr 吐栈
        _configured = True
        return logger


def _console_enabled() -> bool:
    return str(os.environ.get("LCA_LOG_CONSOLE", "1")).strip().lower() not in (
        "0", "false", "off", "no")


def get_logger(name: str = "") -> logging.Logger:
    configure()
    return logging.getLogger(f"{_NAME}.{name}" if name else _NAME)


def event(logger: logging.Logger, level: int, name: str, msg: str = "",
          *, exc_info: bool = False, **attrs: Any) -> None:
    """记一条结构化事件。`attrs` 里的正文会在落盘时脱敏。"""
    clean = {k: v for k, v in attrs.items() if k not in _RESERVED}
    extra: dict[str, Any] = {"event": name, "attrs": clean}
    # 关联 id 提升为一级字段，便于按 trace_id 过滤；没传的由 ContextFilter 补
    for key in ("trace_id", "session_id", "turn_id"):
        if key in clean:
            extra[key] = str(clean.pop(key) or "")
    logger.log(level, msg or name, extra=extra, exc_info=exc_info)


def reset() -> None:
    """仅供测试：清掉 handler 与配置缓存，让下一次 get_logger 重读环境变量。"""
    global _configured
    with _lock:
        logger = logging.getLogger(_NAME)
        for h in list(logger.handlers):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:                   # noqa: BLE001
                pass
        logger.setLevel(INFO)
        _configured = False
