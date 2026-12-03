# -*- coding: utf-8 -*-
"""关系库：会话原文与摘要都放进 SQLite，用摘要 id 把两边挂起来。

为什么在 JSONL 之外还要一个库
----------------------------
JSONL 能存、也能 cat，但它答不了下面三个问题：
    · 第 3 段摘要覆盖的是哪几轮？那几轮的原文现在还在不在？
    · 「房东不退押金」这句话出现在第几轮、被哪几段摘要引用过？
    · 上一次压缩压到第几轮了，下一段该从哪开始？
这三个问题都要"按条件找行"，JSONL 只能全量扫描，扫完还得自己维护游标。
关系库把 `摘要 ↔ 原文` 变成一张关联表，摘要 id 是主键，原文用 turn_id 挂上去。

三张表（= 用户要求的"摘要 id 关联原文"）
---------------------------------------
    turns          一轮一行：问题、回答、RAG 原文、完整消息、工具记录
    summaries      一段摘要一行：summary_id、覆盖的轮次区间、正文、是否已被合并
    summary_turns  摘要 ↔ 轮次 的多对多关联表（关联的落地形态）

为什么摘要要分段，而不是一路合并成一段
--------------------------------------
合并成一段意味着每压一轮都要把"整段摘要 + 新一轮"重写一遍，越到后面越慢，
而且每次重写都是一次有损压缩，事实会一轮一轮掉。分段则是：新挤出去的轮次
单独成一段（只压一次，之后不再动），段数多了再按预算把**旧段**合并一次。
每段都有独立的 summary_id，出了问题能直接定位到"这段摘要写的是第几轮到第几轮"。

JSONL 仍然保留并继续写：追加即写、断电只毁一行、cat 就能人工核对。
两者不冲突——库里查关系，文件里留原样。
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    turn_id     TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    idx         INTEGER NOT NULL DEFAULT 0,
    ts          REAL NOT NULL DEFAULT 0,
    question    TEXT NOT NULL DEFAULT '',
    answer      TEXT NOT NULL DEFAULT '',
    rag_text    TEXT NOT NULL DEFAULT '',
    messages    TEXT NOT NULL DEFAULT '[]',
    tool_calls  TEXT NOT NULL DEFAULT '[]',
    flags       TEXT NOT NULL DEFAULT '[]',
    usage       TEXT NOT NULL DEFAULT '{}',
    system_hash TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_turns_session ON turns(session_id, idx);

CREATE TABLE IF NOT EXISTS summaries (
    summary_id    TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL,
    from_index    INTEGER NOT NULL DEFAULT 0,
    to_index      INTEGER NOT NULL DEFAULT 0,
    turns         INTEGER NOT NULL DEFAULT 0,
    chars         INTEGER NOT NULL DEFAULT 0,
    text          TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL DEFAULT '',
    superseded_by TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_summaries_session ON summaries(session_id, from_index);

CREATE TABLE IF NOT EXISTS summary_turns (
    summary_id TEXT NOT NULL,
    turn_id    TEXT NOT NULL,
    idx        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (summary_id, turn_id)
);
CREATE INDEX IF NOT EXISTS ix_summary_turns_turn ON summary_turns(turn_id);
"""

# 同一个库文件只建一次表：MemoryStore 会被反复 new（网页层每次删会话都新建一个），
# 每次都跑一遍 DDL 没必要，WAL 的 pragma 更是写操作。
_INITED: set[str] = set()
_INIT_LOCK = threading.Lock()


def new_summary_id() -> str:
    return "sm_" + uuid.uuid4().hex[:10]


def _json(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


def _loads(text: str, fallback: Any) -> Any:
    try:
        v = json.loads(text or "")
        return v if isinstance(v, type(fallback)) else fallback
    except (json.JSONDecodeError, TypeError):
        return fallback


class RelationStore:
    """会话原文 + 分段摘要的关系库。方法都是同步短事务，够快也够省心。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init()

    # ------------------------------------------------------------------ 连接
    def _init(self) -> None:
        key = str(self.path.resolve())
        with _INIT_LOCK:
            if key in _INITED and self.path.exists():
                return
            conn = self._conn()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA)
                conn.commit()
            finally:
                conn.close()
            _INITED.add(key)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.path), timeout=5.0)
        c.row_factory = sqlite3.Row
        return c

    @contextlib.contextmanager
    def _cursor(self) -> Iterator[sqlite3.Connection]:
        """一次调用一条连接：网页层是多线程的，共享连接要处处加锁，不如各开各的。"""
        with self._lock:
            conn = self._conn()
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------ 轮次
    def save_turn(self, payload: dict) -> None:
        """落一轮原文。payload 是已脱敏的 TurnRecord.to_dict()。"""
        with self._cursor() as c:
            c.execute(
                "INSERT OR REPLACE INTO turns(turn_id, session_id, idx, ts, question,"
                " answer, rag_text, messages, tool_calls, flags, usage, system_hash)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (str(payload.get("turn_id") or ""), str(payload.get("session_id") or ""),
                 int(payload.get("index") or 0), float(payload.get("ts") or 0),
                 payload.get("question") or "", payload.get("answer") or "",
                 payload.get("rag_text") or "",
                 _json(payload.get("messages") or []),
                 _json(payload.get("tool_calls") or []),
                 _json(payload.get("flags") or []),
                 _json(payload.get("usage") or {}),
                 payload.get("system_hash") or ""))

    def load_turns(self, session_id: str) -> list[dict]:
        with self._cursor() as c:
            rows = c.execute("SELECT * FROM turns WHERE session_id=? ORDER BY idx",
                             (session_id,)).fetchall()
        return [_row_to_turn(r) for r in rows]

    def turn_ids(self, session_id: str) -> list[str]:
        with self._cursor() as c:
            rows = c.execute("SELECT turn_id FROM turns WHERE session_id=? ORDER BY idx",
                             (session_id,)).fetchall()
        return [r["turn_id"] for r in rows]

    def count_turns(self, session_id: str) -> int:
        with self._cursor() as c:
            row = c.execute("SELECT COUNT(*) AS n FROM turns WHERE session_id=?",
                            (session_id,)).fetchone()
        return int(row["n"] if row else 0)

    # ------------------------------------------------------------------ 摘要
    def add_summary(self, session_id: str, text: str, turn_ids: list[str],
                    from_index: int, to_index: int) -> dict:
        """新增一段摘要，并把它覆盖的轮次逐条挂进关联表。"""
        sid = new_summary_id()
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        ids = [t for t in (turn_ids or []) if t]
        with self._cursor() as c:
            c.execute(
                "INSERT INTO summaries(summary_id, session_id, from_index, to_index,"
                " turns, chars, text, created_at) VALUES(?,?,?,?,?,?,?,?)",
                (sid, session_id, int(from_index), int(to_index), len(ids),
                 len(text or ""), text or "", now))
            # 关联表按 (summary_id, turn_id) 去重，重复挂不会报错
            c.executemany(
                "INSERT OR IGNORE INTO summary_turns(summary_id, turn_id, idx)"
                " VALUES(?,?,?)",
                [(sid, tid, int(from_index) + i) for i, tid in enumerate(ids)])
        return {"summary_id": sid, "session_id": session_id,
                "from_index": int(from_index), "to_index": int(to_index),
                "turns": len(ids), "chars": len(text or ""), "text": text or "",
                "created_at": now, "superseded_by": ""}

    def load_summaries(self, session_id: str) -> list[dict]:
        """未被合并掉的摘要段，按覆盖区间从早到晚。"""
        with self._cursor() as c:
            rows = c.execute(
                "SELECT * FROM summaries WHERE session_id=? AND superseded_by=''"
                " ORDER BY from_index, created_at", (session_id,)).fetchall()
        return [dict(r) for r in rows]

    def merge_summaries(self, session_id: str, segs: list[dict], text: str) -> dict:
        """把几段旧摘要合并成一段新的。

        旧段不删，只打 `superseded_by`：这样"这段原文当年被哪段摘要概括过"
        这条历史还在，事后复盘能追；对外的上下文只读未被替代的段。
        """
        if not segs:
            return {}
        tids: list[str] = []
        for s in segs:
            tids.extend(self.summary_turn_ids(s["summary_id"]))
        lo = min(int(s.get("from_index") or 0) for s in segs)
        hi = max(int(s.get("to_index") or 0) for s in segs)
        seg = self.add_summary(session_id, text, list(dict.fromkeys(tids)), lo, hi)
        with self._cursor() as c:
            c.executemany(
                "UPDATE summaries SET superseded_by=? WHERE summary_id=?",
                [(seg["summary_id"], s["summary_id"]) for s in segs])
        return seg

    def summary_turn_ids(self, summary_id: str) -> list[str]:
        """摘要 id → 它覆盖的原文 turn_id（关联表的正查）。"""
        with self._cursor() as c:
            rows = c.execute(
                "SELECT turn_id FROM summary_turns WHERE summary_id=? ORDER BY idx",
                (summary_id,)).fetchall()
        return [r["turn_id"] for r in rows]

    def summaries_of_turn(self, turn_id: str) -> list[str]:
        """原文 turn_id → 引用过它的摘要 id（关联表的反查，复盘用）。"""
        with self._cursor() as c:
            rows = c.execute(
                "SELECT summary_id FROM summary_turns WHERE turn_id=?", (turn_id,)
            ).fetchall()
        return [r["summary_id"] for r in rows]

    def replace_summaries(self, session_id: str, text: str, through_index: int,
                          turn_ids: list[str] | None = None) -> dict:
        """清空本会话摘要，只留一段（兼容老的整段摘要写入路径）。"""
        self.clear_summaries(session_id)
        return self.add_summary(session_id, text, list(turn_ids or []),
                                1, int(through_index))

    def clear_summaries(self, session_id: str) -> None:
        with self._cursor() as c:
            ids = [r["summary_id"] for r in c.execute(
                "SELECT summary_id FROM summaries WHERE session_id=?",
                (session_id,)).fetchall()]
            if ids:
                c.executemany("DELETE FROM summary_turns WHERE summary_id=?",
                              [(i,) for i in ids])
            c.execute("DELETE FROM summaries WHERE session_id=?", (session_id,))

    # ------------------------------------------------------------------ 运维
    def purge(self, session_id: str) -> None:
        """永久删除：原文、摘要、关联行全清。删目录之后必须调这个。"""
        with self._cursor() as c:
            ids = [r["summary_id"] for r in c.execute(
                "SELECT summary_id FROM summaries WHERE session_id=?",
                (session_id,)).fetchall()]
            if ids:
                c.executemany("DELETE FROM summary_turns WHERE summary_id=?",
                              [(i,) for i in ids])
            c.execute("DELETE FROM summaries WHERE session_id=?", (session_id,))
            c.execute("DELETE FROM turns WHERE session_id=?", (session_id,))

    def sessions(self) -> list[str]:
        with self._cursor() as c:
            rows = c.execute("SELECT DISTINCT session_id FROM turns"
                             " ORDER BY session_id").fetchall()
        return [r["session_id"] for r in rows]

    def stats(self, session_id: str) -> dict:
        segs = self.load_summaries(session_id)
        return {
            "turns": self.count_turns(session_id),
            "summary_segments": len(segs),
            "summary_chars": sum(len(s.get("text") or "") for s in segs),
            "summarized_through": max([int(s.get("to_index") or 0) for s in segs] or [0]),
        }


def _row_to_turn(row: sqlite3.Row) -> dict:
    return {
        "turn_id": row["turn_id"], "session_id": row["session_id"],
        "index": row["idx"], "ts": row["ts"],
        "question": row["question"], "answer": row["answer"],
        "rag_text": row["rag_text"],
        "messages": _loads(row["messages"], []),
        "tool_calls": _loads(row["tool_calls"], []),
        "flags": _loads(row["flags"], []),
        "usage": _loads(row["usage"], {}),
        "system_hash": row["system_hash"],
    }
