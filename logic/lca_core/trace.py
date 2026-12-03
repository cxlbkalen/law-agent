# -*- coding: utf-8 -*-
"""全链路 trace：一个用户轮次的所有动作，落成一条可回溯的时间线。

存在的理由
----------
这条链路有四层（输入 → 检索 → 上下文 → 编排），每层都有自己 `trace: list[str]` 的散文。
散文能给人看，但回答不了下面这些问题，而那些正是线上排障真正要问的：

    · 这一轮到底调了几次模型、花了多少 token、钱花在哪一步？
    · 法条是谁检的、检的什么词、命中几条、是不是降级了？
    · 上下文里塞了几轮、摘要多少字、系统提示词还是那一版吗？
    · 三个子任务哪个重试了、为什么重试、第几轮才过？
    · 用户说"答得不对"，这一轮到底走了哪条分支？

所以这里用**结构化事件**（span 树）而不是字符串：一条事件一行 JSON，
带 `trace_id / span_id / parent / stage / name / status / ms / attrs`，
可以按 stage 聚合、按 parent 还原调用树、按 trace_id 串起全链路。

为什么用 contextvar 而不是改函数签名
----------------------------------
层间契约规定"只走 types.py + 门面"。为了埋点给每层都加一个 `tracer` 参数，
会把这个契约打穿。所以用 contextvar 做隐式上下文：
有 trace 时 `span()` 记录，没有时是一个 no-op，业务代码完全不感知。
`use_trace(id)` 是给 LangGraph 这种"可能换线程跑节点"的场景兜底的——
context 丢了就按 id 从注册表里捞回来。

三条硬约束
----------
1. **埋点绝不打断业务**：所有记录/落盘都吞异常，宁可丢一条 trace，不能丢一次答复。
2. **默认不存正文**：`LCA_TRACE_TEXT=0` 时只记长度，正文一律不落盘（法律场景全是隐私）。
   但错误/降级原因照实记——那是排障唯一的线索，压成 `<18字>` 就白记了。
3. **落盘是追加写**：一天一个目录，一轮一个文件，外加一行 index，崩了也能查已写的部分。

用法
----
    with turn(session_id="u1") as tr:          # 一轮的边界
        with span("search", "retrieval", query=q) as sp:
            sp.set(hits=3)
        print(tr.summary())

    python -m lca_core list|tree|stats|clean   # 看落盘的 trace
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .redact import redact_obj

# 会带用户正文的字段名：这些按 LCA_TRACE_TEXT 决定存不存、存多少
TEXT_KEYS = {"query", "question", "answer", "text", "content", "prompt", "output",
             "snippet", "hint", "reason", "goal"}

STAGES = ("turn", "user_input", "retrieval", "agent_context", "orchestration",
          "llm", "tool", "memory")


def _now() -> float:
    return time.time()


def _iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or _now()).isoformat(timespec="milliseconds")


def _sid() -> str:
    return "s" + uuid.uuid4().hex[:8]


# --------------------------------------------------------------------- 配置
def _enabled() -> bool:
    v = os.environ.get("LCA_TRACE")
    return True if v is None else v.strip().lower() not in ("0", "false", "off", "no")


def _text_limit() -> int:
    try:
        return max(0, int(os.environ.get("LCA_TRACE_TEXT") or 0))
    except (TypeError, ValueError):
        return 0


def trace_dir() -> Path:
    p = os.environ.get("LCA_TRACE_DIR")
    if p:
        return Path(p)
    return Path(__file__).resolve().parents[1] / ".data" / "traces"


# --------------------------------------------------------------------- 事件
@dataclass
class TraceEvent:
    span_id: str
    parent: str
    stage: str
    name: str
    start: float
    ms: float
    status: str = "ok"          # ok / error / degraded / skipped
    attrs: dict = field(default_factory=dict)
    error: str = ""
    trace_id: str = ""

    def to_dict(self) -> dict:
        return {
            "ts": _iso(self.start),
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent": self.parent,
            "stage": self.stage,
            "name": self.name,
            "status": self.status,
            "ms": round(self.ms, 1),
            "attrs": self.attrs,
            "error": self.error,
        }

    def line(self) -> str:
        bits = [f"{self.stage}.{self.name}", f"{self.ms:.0f}ms"]
        if self.status != "ok":
            bits.append(self.status)
        if self.attrs:
            bits.append(" ".join(f"{k}={_short(v)}" for k, v in self.attrs.items()))
        return " · ".join(bits)


def _short(v: Any) -> str:
    s = str(v)
    return s if len(s) <= 40 else s[:40] + "…"


# --------------------------------------------------------------------- 取值清洗
def _clean(key: str, value: Any) -> Any:
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_clean(key, v) for v in value[:20]]
    if isinstance(value, dict):
        return {str(k): _clean(str(k), v) for k, v in list(value.items())[:20]}
    s = str(value)
    if key in TEXT_KEYS:
        return _clip_text(s)
    return s if len(s) <= 160 else s[:160] + "…"


def _clip_text(s: str) -> str:
    limit = _text_limit()
    if limit <= 0:
        return f"<{len(s)}字>"
    return s if len(s) <= limit else s[:limit] + f"…<共{len(s)}字>"


def _clip_note(s: str, limit: int = 200) -> str:
    """错误与降级原因照实记，不受 `LCA_TRACE_TEXT` 影响。

    它们是**系统自己产生的话**（HTTP 400、引擎导入失败、哪条依赖没满足），
    排障全靠它；要是也压成 `<18字>`，trace 就只剩一堆没法用的占位符了。
    """
    s = (s or "").strip().replace("\n", " ")
    return s if len(s) <= limit else s[:limit] + "…"


# --------------------------------------------------------------------- span
class _NullSpan:
    """没有 trace 时用的空壳，业务代码不用判断 None。"""

    span_id = ""        # 有些地方要把 span id 回填到结果里（如 DebateResult）

    def __enter__(self) -> "_NullSpan":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def set(self, **attrs) -> "_NullSpan":
        return self

    def fail(self, error: str) -> "_NullSpan":
        return self

    def degrade(self, reason: str = "") -> "_NullSpan":
        return self

    def skip(self, reason: str = "") -> "_NullSpan":
        return self


NULL_SPAN = _NullSpan()


class Span:
    def __init__(self, trace: "Trace", stage: str, name: str, attrs: dict):
        self.trace = trace
        self.stage = stage
        self.name = name
        self.attrs = {k: _clean(k, v) for k, v in attrs.items()}
        self.span_id = _sid()
        self.parent = ""
        self.start = _now()
        self._token = None
        self.status = "ok"
        self.error = ""

    def __enter__(self) -> "Span":
        self.parent = _current_span() or ""
        self._token = _span_var.set(self.span_id)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        ms = (_now() - self.start) * 1000
        if exc is not None:
            self.status = "error"
            self.error = f"{exc_type.__name__}: {exc}"
        if self._token is not None:
            try:
                _span_var.reset(self._token)
            except ValueError:
                _span_var.set("")
        self.trace._record(TraceEvent(
            span_id=self.span_id, parent=self.parent, stage=self.stage,
            name=self.name, start=self.start, ms=ms, status=self.status,
            attrs=self.attrs, error=_clip_note(self.error),
            trace_id=self.trace.trace_id))
        return False                    # 不吞业务异常：埋点只记录，不改变控制流

    # 中途补充信息（比如拿到响应后再填 token 数）
    def set(self, **attrs) -> "Span":
        for k, v in attrs.items():
            self.attrs[k] = _clean(k, v)
        return self

    def fail(self, error: str) -> "Span":
        self.status = "error"
        self.error = str(error)
        return self

    def degrade(self, reason: str = "") -> "Span":
        self.status = "degraded"
        if reason:
            self.attrs["degrade_reason"] = _clip_note(str(reason))
        return self

    def skip(self, reason: str = "") -> "Span":
        """主动不做（比如"这个子任务不需要检索"）——和失败要区分开。"""
        self.status = "skipped"
        if reason:
            self.attrs["skip_reason"] = _clip_note(str(reason))
        return self


# --------------------------------------------------------------------- Trace
class Trace:
    def __init__(self, *, trace_id: str = "", session_id: str = "",
                 turn_id: str = "", name: str = "turn", enabled: bool | None = None):
        self.trace_id = trace_id or ("tr_" + uuid.uuid4().hex[:16])
        self.session_id = session_id or ""
        self.turn_id = turn_id or ""
        self.name = name
        self.enabled = _enabled() if enabled is None else bool(enabled)
        self.started = _now()
        self.events: list[TraceEvent] = []
        self.status = "ok"
        self.error = ""
        self.saved_path = ""
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 记录
    def span(self, name: str, stage: str = "turn", **attrs) -> Span | _NullSpan:
        if not self.enabled:
            return NULL_SPAN
        return Span(self, stage, name, attrs)

    def event(self, name: str, stage: str = "turn", *, status: str = "ok",
              ms: float = 0.0, **attrs) -> None:
        if not self.enabled:
            return
        parent = _current_span() or ""
        self._record(TraceEvent(span_id=_sid(), parent=parent, stage=stage,
                                name=name, start=_now(), ms=ms, status=status,
                                attrs={k: _clean(k, v) for k, v in attrs.items()},
                                trace_id=self.trace_id))

    def _record(self, ev: TraceEvent) -> None:
        try:
            with self._lock:
                self.events.append(ev)
        except Exception:      # noqa: BLE001  埋点不许打断业务
            pass

    # ------------------------------------------------------------------ 收尾
    def finish(self, status: str = "ok", **attrs) -> "Trace":
        self.status = status
        if status == "error" and not self.error:
            self.error = str(attrs.get("error") or "未知错误")
        self.event("finish", "turn", status=status, **attrs)
        return self

    @property
    def ms(self) -> float:
        return sum(e.ms for e in self.events if e.stage == "turn") or \
            (_now() - self.started) * 1000

    # ------------------------------------------------------------------ 派生
    def summary(self) -> dict:
        stages: dict[str, dict] = {}
        llm = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
               "reasoning_tokens": 0, "retries": 0}
        rag = {"calls": 0, "skipped": 0, "hits": 0, "degraded": 0, "cached": 0,
               "ms": 0.0}
        errors: list[str] = []
        for e in self.events:
            s = stages.setdefault(e.stage, {"count": 0, "ms": 0.0, "errors": 0})
            s["count"] += 1
            s["ms"] = round(s["ms"] + e.ms, 1)
            if e.status == "error":
                s["errors"] += 1
                errors.append(f"{e.stage}.{e.name}: {e.error or '未知错误'}")
            if e.stage == "llm":
                llm["calls"] += 1
                for key, attr in (("prompt_tokens", "prompt_tokens"),
                                  ("completion_tokens", "completion_tokens"),
                                  ("reasoning_tokens", "reasoning_tokens"),
                                  ("retries", "retries")):
                    v = e.attrs.get(attr)
                    if isinstance(v, int):
                        llm[key] += v
            if e.stage == "retrieval" and e.name == "search":
                # 只有"真打了引擎"才算一次检索：
                #   · skipped（任务不需要）不是检索；
                #   · cached（重试复用上次结果）也不是新检索。
                # 否则"3 个任务里 1 个需要法条"会被读成"检索了 5 次"，
                # 和 FlowStats.rag_calls 也对不上账。
                if e.status == "skipped":
                    rag["skipped"] += 1
                    continue
                if e.attrs.get("cached"):
                    rag["cached"] += 1
                    continue
                rag["calls"] += 1
                rag["ms"] = round(rag["ms"] + e.ms, 1)
                if e.status == "degraded":
                    rag["degraded"] += 1
                hits = e.attrs.get("hits")
                if isinstance(hits, int):
                    rag["hits"] += hits

        cost = _cost(llm["prompt_tokens"], llm["completion_tokens"])
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "status": self.status,
            "ms": round(self.ms, 1),
            "events": len(self.events),
            "stages": stages,
            "llm": llm,
            "retrieval": rag,
            "cost": cost,
            "errors": errors,
        }

    def tree(self) -> str:
        """人看的调用树：按 parent 还原层级，按开始时间排序。"""
        if not self.events:
            return f"{self.name} · 无事件"
        kids: dict[str, list[TraceEvent]] = {}
        for e in self.events:
            kids.setdefault(e.parent, []).append(e)
        for v in kids.values():
            v.sort(key=lambda x: x.start)
        lines = [f"{self.name} · {self.ms:.0f}ms · {self.status} · {self.trace_id}"]

        def walk(parent: str, prefix: str) -> None:
            items = kids.get(parent, [])
            for i, e in enumerate(items):
                last = i == len(items) - 1
                lines.append(f"{prefix}{'└─' if last else '├─'} {e.line()}")
                walk(e.span_id, prefix + ("   " if last else "│  "))

        walk("", "")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "started": _iso(self.started),
            "summary": self.summary(),
            "events": [e.to_dict() for e in self.events],
        }

    # ------------------------------------------------------------------ 落盘
    def save(self, directory: str | Path | None = None) -> str:
        """写 <dir>/<日期>/<trace_id>.jsonl + 追加一行 index。失败只返回空串。"""
        try:
            root = Path(directory) if directory else trace_dir()
            day = datetime.fromtimestamp(self.started).strftime("%Y-%m-%d")
            folder = root / day
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{self.trace_id}.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for e in self.events:
                    # 落盘前脱敏：日志会被反复读（排障、采集、同事协作），
                    # 是 PII 留存时间最长的一处。当轮内存里的原文不受影响。
                    f.write(json.dumps(redact_obj(e.to_dict()), ensure_ascii=False) + "\n")
            summary = self.summary()
            index_line = {
                "trace_id": self.trace_id,
                "turn_id": self.turn_id,
                "session_id": self.session_id,
                "started": _iso(self.started),
                "status": self.status,
                "ms": summary["ms"],
                "llm_calls": summary["llm"]["calls"],
                "tokens": summary["llm"]["prompt_tokens"] + summary["llm"]["completion_tokens"],
                "rag_calls": summary["retrieval"]["calls"],
                "events": summary["events"],
            }
            with open(root / "index.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(index_line, ensure_ascii=False) + "\n")
            self.saved_path = str(path)
            return str(path)
        except Exception:      # noqa: BLE001  落盘失败不能影响答复
            return ""


def _cost(prompt_tokens: int, completion_tokens: int) -> dict:
    """按 LCA_PRICE_INPUT / LCA_PRICE_OUTPUT（每百万 token 单价）估算，未配置则不报。"""
    try:
        p_in = float(os.environ.get("LCA_PRICE_INPUT") or 0)
        p_out = float(os.environ.get("LCA_PRICE_OUTPUT") or 0)
    except (TypeError, ValueError):
        return {}
    if not (p_in or p_out):
        return {}
    return {
        "input": round(prompt_tokens / 1_000_000 * p_in, 6),
        "output": round(completion_tokens / 1_000_000 * p_out, 6),
        "total": round(prompt_tokens / 1_000_000 * p_in
                       + completion_tokens / 1_000_000 * p_out, 6),
        "currency": os.environ.get("LCA_PRICE_CURRENCY") or "CNY",
    }


# --------------------------------------------------------------------- 上下文
_trace_var: ContextVar[Trace | None] = ContextVar("lca_trace", default=None)
_span_var: ContextVar[str] = ContextVar("lca_span", default="")
_REGISTRY: dict[str, Trace] = {}
_REG_LOCK = threading.Lock()


def current() -> Trace | None:
    return _trace_var.get()


def current_span() -> str:
    return _span_var.get()


_current_span = current_span


def trace_of(trace_id: str) -> Trace | None:
    if not trace_id:
        return None
    with _REG_LOCK:
        return _REGISTRY.get(trace_id)


def span(name: str, stage: str = "turn", **attrs):
    """记录一段耗时。没有激活的 trace 时是空操作。"""
    tr = _trace_var.get()
    return tr.span(name, stage, **attrs) if tr is not None else NULL_SPAN


def event(name: str, stage: str = "turn", *, status: str = "ok", **attrs) -> None:
    tr = _trace_var.get()
    if tr is not None:
        tr.event(name, stage, status=status, **attrs)


_REG_LIMIT = 200        # 注册表只在内存里，给"最近几轮"重绑用，不能无限长


def bind(trace: Trace | None):
    """把 trace 绑到当前上下文，返回 token 供 unbind。"""
    if trace is not None:
        with _REG_LOCK:
            _REGISTRY[trace.trace_id] = trace
            while len(_REGISTRY) > _REG_LIMIT:
                _REGISTRY.pop(next(iter(_REGISTRY)))     # FIFO 淘汰
    return _trace_var.set(trace)


def unbind(token) -> None:
    try:
        _trace_var.reset(token)
    except (ValueError, RuntimeError):
        _trace_var.set(None)
    _span_var.set("")


@contextmanager
def use_trace(trace_id: str):
    """按 id 重新绑定 trace（LangGraph 换线程跑节点时，contextvar 会丢）。

    和 `turn()` 不同，这里**不动当前 span**：它只是一层"重新拿到 trace"的包装，
    退出后要还原成原来的 parent，否则每个节点都会变成根节点，调用树就散了。
    """
    tr = _trace_var.get() or trace_of(trace_id)
    if tr is None:
        yield None
        return
    trace_token = bind(tr)
    span_token = _span_var.set(_span_var.get())      # 占位：退出时还原
    try:
        yield tr
    finally:
        try:
            _trace_var.reset(trace_token)
        except (ValueError, RuntimeError):
            _trace_var.set(None)
        try:
            _span_var.reset(span_token)
        except (ValueError, RuntimeError):
            pass


@contextmanager
def turn(session_id: str = "", turn_id: str = "", *, name: str = "turn",
         save: bool = True, directory: str | Path | None = None,
         trace_id: str = ""):
    """一轮对话的 trace 边界。

    已经在一轮里（例如编排层调用下层）就只加一个子 span，不再另开文件；
    否则新建一个 trace，退出时落盘。

    `trace_id` 允许调用方预先生成：Web 层在调用 Agent 前就要把 id 写进日志，
    这样即使这一轮在起 trace 之前就炸了，日志和 trace 仍然对得上。
    """
    outer = _trace_var.get()
    if outer is not None:
        with outer.span(name, "turn"):
            yield outer
        return

    tr = Trace(trace_id=trace_id, session_id=session_id, turn_id=turn_id, name=name)
    if not tr.enabled:
        yield tr
        return
    token = bind(tr)
    try:
        with tr.span(name, "turn"):
            yield tr
    except BaseException as exc:            # 异常轮次必须如实标红，不能落一条 ok
        tr.error = f"{type(exc).__name__}: {exc}"
        tr.finish("error", error=_clip_note(tr.error))
        raise
    finally:
        unbind(token)
        if save:
            tr.save(directory)


def new_trace(session_id: str = "", turn_id: str = "", **kw) -> Trace:
    return Trace(session_id=session_id, turn_id=turn_id, **kw)


# --------------------------------------------------------------------- CLI
def _cli(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m lca_core",
                                 description="全链路 trace 查看器")
    ap.add_argument("action", nargs="?", default="list",
                    choices=["list", "show", "stats", "tree", "clean", "prune", "logs"])
    ap.add_argument("trace_id", nargs="?", default="", help="show/tree 用")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--days", type=int, default=1, help="stats/clean 看几天")
    ap.add_argument("--dir", default="", help="trace 目录（默认 .data/traces）")
    ap.add_argument("--json", action="store_true")
    # logs 专用
    ap.add_argument("--log-dir", default="", help="日志目录（默认 .data/logs）")
    ap.add_argument("--tail", type=int, default=50, help="logs 看最后几条")
    ap.add_argument("--level", default="", help="logs 按级别过滤，如 ERROR")
    ap.add_argument("--event", default="", help="logs 按事件名包含匹配")
    # prune 专用：默认与 retention.py 里的常量保持一致
    ap.add_argument("--apply", action="store_true", help="prune 时真删（默认只出清单）")
    ap.add_argument("--trace-days", type=int, default=14)
    ap.add_argument("--memory-days", type=int, default=90)
    ap.add_argument("--session-days", type=int, default=14)
    ap.add_argument("--max-mb", type=int, default=0, help="总量上限，0 为不限")
    args = ap.parse_args(argv)

    root = Path(args.dir) if args.dir else trace_dir()

    if args.action == "logs":
        return _logs_cli(
            Path(args.log_dir) if args.log_dir else None,
            tail=args.tail, level=args.level, event=args.event,
            trace_id=args.trace_id, as_json=args.json)

    if args.action == "list":
        rows = _read_index(root, limit=args.limit)
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return 0
        if not rows:
            print(f"{root} 下还没有 trace")
            return 0
        print(f"{'trace_id':<20}{'started':<26}{'ms':>8}{'llm':>5}{'tok':>8}"
              f"{'rag':>5}  status")
        for r in rows:
            print(f"{r.get('trace_id', ''):<20}{r.get('started', ''):<26}"
                  f"{r.get('ms', 0):>8.0f}{r.get('llm_calls', 0):>5}"
                  f"{r.get('tokens', 0):>8}{r.get('rag_calls', 0):>5}  "
                  f"{r.get('status', '')}")
        return 0

    if args.action == "stats":
        rows = _read_index(root, limit=100000)
        rows = [r for r in rows if _within_days(r.get("started", ""), args.days)]
        if not rows:
            print("没有可统计的 trace")
            return 0
        n = len(rows)
        print(f"最近 {args.days} 天：{n} 轮")
        print(f"  平均耗时 {sum(r.get('ms', 0) for r in rows) / n:.0f} ms")
        print(f"  平均模型调用 {sum(r.get('llm_calls', 0) for r in rows) / n:.1f} 次/轮")
        print(f"  平均 token {sum(r.get('tokens', 0) for r in rows) // n} 个/轮")
        print(f"  平均检索 {sum(r.get('rag_calls', 0) for r in rows) / n:.1f} 次/轮")
        bad = [r for r in rows if r.get("status") != "ok"]
        print(f"  异常轮次 {len(bad)}")
        return 0

    if args.action == "clean":
        # 放在 trace_id 校验之前：清理不需要指定某一条
        removed, kept = _cleanup(root, args.days)
        print(f"已删除 {removed} 个 trace 文件（保留最近 {args.days} 天，剩 {kept} 个）")
        return 0

    if args.action == "prune":
        # trace + memory 一起轮转。默认只出清单，--apply 才真删。
        from .retention import apply as _apply
        from .retention import plan as _plan
        from .retention import prune_index

        p = _plan(trace_days=args.trace_days, memory_days=args.memory_days,
                  session_days=args.session_days, max_mb=args.max_mb,
                  trace_root=root)
        print(p.render())
        if not args.apply:
            print("（以上只是清单，未删任何文件；确认后加 --apply）")
            return 0
        done, freed, errors = _apply(
            p, on_trace_dir=lambda path: prune_index(root, [path.name]))
        print(f"已清理 {done} 项，释放 {freed / 1024 / 1024:.1f} MB")
        for e in errors:
            print(f"  ! {e}")
        return 0 if not errors else 2

    if not args.trace_id:
        ap.error("show/tree 需要 trace_id")

    data = _load(root, args.trace_id)
    if not data:
        print(f"找不到 trace：{args.trace_id}")
        return 1
    events = data.get("events") or []
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    if args.action == "tree" or not args.json:
        print(_render_tree(data, events))
    return 0


def _cleanup(root: Path, days: int) -> tuple[int, int]:
    """删掉过期日目录下的 trace，并把 index 里指向它们的行去掉。

    index.jsonl 是 `list`/`stats` 的唯一数据源：只删文件不清索引，
    界面上就会留一堆点进去找不到的幽灵记录。
    """
    removed = 0
    alive: set[str] = set()
    for day in sorted(root.glob("*")):
        if not day.is_dir():
            continue
        if _within_days(day.name, days):
            alive.update(p.stem for p in day.glob("*.jsonl"))
            continue
        for f in day.glob("*.jsonl"):
            try:
                f.unlink()
                removed += 1
            except OSError:
                alive.add(f.stem)     # 删不掉就当它还在，别把索引清空
    index = root / "index.jsonl"
    if index.exists():
        kept: list[str] = []
        for line in index.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                if json.loads(line).get("trace_id") in alive:
                    kept.append(line)
            except json.JSONDecodeError:
                continue
        index.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return removed, len(alive)


def _read_index(root: Path, limit: int = 20) -> list[dict]:
    path = root / "index.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[::-1][:limit]


def _within_days(stamp: str, days: int) -> bool:
    try:
        t = datetime.fromisoformat(stamp).timestamp()
    except (TypeError, ValueError):
        return True
    return (_now() - t) <= days * 86400


def _load(root: Path, trace_id: str) -> dict:
    for path in root.glob(f"*/{trace_id}.jsonl"):
        events = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if events:
            return {"trace_id": trace_id, "events": events,
                    "path": str(path)}
    return {}


def load_trace(trace_id: str, directory: str | Path | None = None) -> Trace | None:
    """从磁盘还原一条 trace（服务重启后也能查）。

    `trace_of()` 只认内存注册表：上限 200 条，且重启即空。排障时经常是
    "昨天那轮报错、今天才来看"，所以查看器必须能回读 JSONL。
    """
    if not trace_id:
        return None
    root = Path(directory) if directory is not None else trace_dir()
    data = _load(root, trace_id)
    if not data:
        return None
    meta = next((r for r in _read_index(root, 1_000_000)
                 if r.get("trace_id") == trace_id), {})
    tr = Trace(trace_id=trace_id,
               session_id=str(meta.get("session_id") or ""),
               turn_id=str(meta.get("turn_id") or ""),
               enabled=True)
    for raw in data.get("events") or []:
        try:
            start = datetime.fromisoformat(str(raw.get("ts") or "")).timestamp()
        except (TypeError, ValueError):
            start = _now()
        tr.events.append(TraceEvent(
            span_id=str(raw.get("span_id") or ""),
            parent=str(raw.get("parent") or ""),
            stage=str(raw.get("stage") or "turn"),
            name=str(raw.get("name") or ""),
            start=start,
            ms=float(raw.get("ms") or 0),
            status=str(raw.get("status") or "ok"),
            attrs=dict(raw.get("attrs") or {}),
            error=str(raw.get("error") or ""),
            trace_id=trace_id))
    finished = [e for e in tr.events if e.name == "finish"]
    if finished:
        tr.status = finished[-1].status
        tr.error = finished[-1].attrs.get("error", "") or ""
    elif any(e.status == "error" for e in tr.events):
        tr.status = "error"
    tr.saved_path = str(data.get("path") or "")
    return tr


def _render_tree(data: dict, events: list[dict]) -> str:
    kids: dict[str, list[dict]] = {}
    for e in events:
        kids.setdefault(e.get("parent") or "", []).append(e)
    for v in kids.values():
        v.sort(key=lambda x: x.get("ts", ""))
    total = sum(e.get("ms", 0) for e in events if e.get("stage") == "turn")
    lines = [f"{data.get('trace_id')} · {total:.0f}ms · {data.get('path', '')}"]

    def walk(parent: str, prefix: str) -> None:
        items = kids.get(parent, [])
        for i, e in enumerate(items):
            last = i == len(items) - 1
            bits = [f"{e.get('stage')}.{e.get('name')}", f"{e.get('ms', 0):.0f}ms"]
            if e.get("status") not in (None, "ok"):
                bits.append(str(e.get("status")))
            attrs = e.get("attrs") or {}
            if attrs:
                bits.append(" ".join(f"{k}={_short(v)}" for k, v in attrs.items()))
            lines.append(f"{prefix}{'└─' if last else '├─'} " + " · ".join(bits))
            if e.get("error"):
                lines.append(f"{prefix}{'   ' if last else '│  '}  ! {e['error']}")
            walk(e.get("span_id", ""), prefix + ("   " if last else "│  "))

    walk("", "")
    return "\n".join(lines)


def _logs_cli(base: Path | None, *, tail: int = 50, level: str = "",
              event: str = "", trace_id: str = "", as_json: bool = False) -> int:
    """查结构化日志：按 trace_id / 级别 / 事件名过滤，和 trace 用同一个 id。"""
    if base is None:
        from .log import log_dir
        base = log_dir()
    files = sorted(base.glob("lca.log*"), key=lambda p: p.stat().st_mtime) \
        if base.exists() else []
    if not files:
        print(f"{base} 下还没有日志文件")
        return 0
    rows: list[dict] = []
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if level and str(row.get("level") or "").upper() != level.upper():
                continue
            if trace_id and str(row.get("trace_id") or "") != trace_id:
                continue
            if event and event not in str(row.get("event") or ""):
                continue
            rows.append(row)
    rows = rows[-max(1, int(tail)):]
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for r in rows:
        bits = [str(r.get("ts") or ""), str(r.get("level") or ""),
                str(r.get("event") or "")]
        if r.get("trace_id"):
            bits.append(str(r["trace_id"]))
        bits.append(str(r.get("message") or ""))
        print(" ".join(bits))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
