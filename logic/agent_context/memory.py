# -*- coding: utf-8 -*-
"""长期记忆：被压缩挤出上下文的原始对话，全文落盘在这里。

为什么必须落原文：摘要是"有损压缩"，一旦用户追问"我刚才说的第二笔转账是多少"，
只有原文能回答。所以摘要只负责"省 token"，记忆负责"不丢事实"。

存储布局（一个会话一个目录 + 一个全局关系库）：
    <root>/index.db             关系库：原文与摘要的关联（见 relations.py）
    <root>/<session_key>/
        turns.jsonl    一轮一行，TurnRecord 的完整 JSON（含 RAG 原文与工具记录）
        summary.json   旧的整段摘要（只读兼容，新写入走关系库）
        meta.json      会话元信息（创建时间、轮数）

为什么两套并存
--------------
JSONL 是"原样"，关系库是"关系"：
    · JSONL 追加即写、断电只毁一行、cat 就能人工核对 —— 它是最后一道保险；
    · SQLite 能按条件查（这段摘要覆盖哪几轮、这句话在哪一轮、压缩到第几轮了），
      也是"摘要 id ↔ 原文"这条关联唯一能落地的地方。
写入时两边都写；读取时以关系库为准，发现库里的行数少于文件就自动回填
（首次跑新版本、或某次写库失败，都会在这一步自愈，不用手工迁移）。

与 PII 脱敏的边界（重要）
-------------------------
落盘前会过一遍 `lca_core.redact`，但**只遮能直接定位到自然人的强标识**：
身份证、手机号、银行卡号、邮箱、车牌。金额、日期、地址、姓名一律保留原文——
"第二笔转账 3 万""2024-01-05 离职"正是这条记忆存在的理由，抹掉就没用了。
换句话说：脱敏挡的是"这段日志能指向谁"，不是"这段事实说了什么"。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from .relations import RelationStore
from .types import TurnRecord

from lca_core.redact import redact, redact_obj

_SAFE = re.compile(r"[^0-9A-Za-z_.\-\u4e00-\u9fff]+")

# 同一个库文件，一个进程只留一个 RelationStore（也就只有一把写锁）。
_STORES: dict[str, RelationStore] = {}
_STORES_LOCK = threading.Lock()


def _shared_store(path: Path) -> RelationStore:
    key = str(path.resolve())
    with _STORES_LOCK:
        st = _STORES.get(key)
        if st is None:
            st = RelationStore(path)
            _STORES[key] = st
        return st


class MemoryStore:
    """会话原文归档 + 分段摘要持久化。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # 进程内缓存：一次会话会反复读，避免每轮重扫文件
        self._turns: dict[str, list[TurnRecord]] = {}
        self._summaries: dict[str, list[dict]] = {}
        self._db: RelationStore | None = None

    # ------------------------------------------------------------------ 关系库
    @property
    def db(self) -> RelationStore:
        """懒加载：只读会话列表的接口（网页首页）不必为此打开一次 SQLite。

        同一进程里所有 `MemoryStore` 共用同一个库实例（见 `_shared_store`）：
        网页层是多线程的，每个实例各持一把锁 = 多个线程同时写库，SQLite 会
        直接甩 SQLITE_BUSY（这类失败是静默的，表现为"JSONL 有、库里少几行"）。
        共用实例后写入天然串行，读走 WAL，不再有这个窗口。
        """
        if self._db is None:
            self._db = _shared_store(self.root / "index.db")
        return self._db

    # ------------------------------------------------------------------ 路径
    @staticmethod
    def key(session_id: str) -> str:
        """会话名要能当目录名：去掉路径分隔符与通配符，保留中文可读性。"""
        k = _SAFE.sub("_", (session_id or "default").strip())[:64]
        return k.strip("._") or "default"

    def session_dir(self, session_id: str, *, create: bool = False) -> Path:
        """会话目录。**默认不建**——读操作不该在磁盘上留东西。

        以前这里默认 `mkdir`，结果"查一个不存在的会话"也会建出空目录，
        永久删除之后再读一次，目录还会"复活"（虽然没数据，但看着像没删干净）。
        只有真正要写文件的地方才传 `create=True`。
        """
        d = self.root / self.key(session_id)
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def _turns_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "turns.jsonl"

    def _summary_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "summary.json"

    def _meta_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "meta.json"

    # ------------------------------------------------------------------ 轮次
    def load_turns(self, session_id: str) -> list[TurnRecord]:
        sid = self.key(session_id)
        if sid in self._turns:
            return list(self._turns[sid])
        turns = self._load_from_db(session_id)
        self._turns[sid] = turns
        return list(turns)

    def _load_from_db(self, session_id: str) -> list[TurnRecord]:
        """关系库优先；库里比文件少就回填一次（自愈，不需要手工迁移）。"""
        sid = self.key(session_id)
        rows: list[dict] = []
        try:
            rows = self.db.load_turns(sid)
            if len(rows) < _jsonl_lines(self._turns_path(session_id)):
                self._backfill(sid)
                rows = self.db.load_turns(sid)
        except Exception:                     # noqa: BLE001  库坏了不能连记忆一起丢
            rows = []
        if rows:
            turns = [TurnRecord.from_dict(d) for d in rows]
        else:
            turns = _read_jsonl(self._turns_path(session_id))
        turns.sort(key=lambda t: t.index)
        return turns

    def _backfill(self, session_id: str) -> None:
        """把 JSONL 里的旧存档补进关系库。解析不了的坏行照旧跳过。"""
        self.db  # 确保库与表已就绪
        for rec in _read_jsonl(self._turns_path(session_id)):
            try:
                self.db.save_turn(redact_obj(rec.to_dict()))
            except Exception:                 # noqa: BLE001
                continue

    def append_turn(self, rec: TurnRecord) -> bool:
        """追加一轮。同一 turn_id 重复写入视为重试，直接忽略（幂等）。"""
        sid = self.key(rec.session_id)
        cur = self.load_turns(rec.session_id)
        if any(t.turn_id == rec.turn_id for t in cur):
            return False
        payload = redact_obj(rec.to_dict())
        line = json.dumps(payload, ensure_ascii=False)
        self.session_dir(rec.session_id, create=True)     # 真正要写文件，才允许建目录
        with open(self._turns_path(rec.session_id), "a", encoding="utf-8") as f:
            f.write(line + "\n")
        try:
            self.db.save_turn(payload)
        except Exception:                     # noqa: BLE001
            # JSONL 已经写成功，这一轮记忆不会丢；下次 load_turns 会回填进库
            self._turns.pop(sid, None)
        cur.append(rec)
        self._turns[sid] = cur
        try:
            self._touch_meta(rec.session_id, len(cur))
        except Exception:                     # noqa: BLE001
            # meta 只是给人看的元信息；写不进去不代表这一轮没存住，
            # 不能因为它的 OSError 把整轮记忆判定为失败。
            pass
        return True

    def next_index(self, session_id: str) -> int:
        turns = self.load_turns(session_id)
        return (turns[-1].index if turns else 0) + 1

    def _touch_meta(self, session_id: str, count: int) -> None:
        path = self._meta_path(session_id)
        self.session_dir(session_id, create=True)
        meta = {}
        if path.exists():
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta = {}
        meta.setdefault("session_id", session_id)
        meta.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
        meta["turns"] = count
        meta["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _atomic_write(path, json.dumps(meta, ensure_ascii=False, indent=2))

    # ------------------------------------------------------------------ 摘要
    def load_summaries(self, session_id: str) -> list[dict]:
        """未被合并掉的摘要段，按覆盖区间从早到晚。每段带自己的 summary_id。"""
        sid = self.key(session_id)
        if sid in self._summaries:
            return [dict(s) for s in self._summaries[sid]]
        segs: list[dict] = []
        try:
            segs = self.db.load_summaries(sid)
        except Exception:                     # noqa: BLE001
            segs = []
        if not segs:
            segs = self._migrate_legacy_summary(session_id)
        self._summaries[sid] = segs
        return [dict(s) for s in segs]

    def _migrate_legacy_summary(self, session_id: str) -> list[dict]:
        """老的 summary.json（整段摘要、无 id）搬成一段带 id 的摘要。

        只在库里查不到任何段时走这条，所以老会话第一次被读到时自动升级，
        之后的读写都走关系库。
        """
        path = self._summary_path(session_id)
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        text = str((raw or {}).get("text") or "").strip()
        through = int((raw or {}).get("through_index") or 0)
        if not text:
            return []
        ids = [t.turn_id for t in _read_jsonl(self._turns_path(session_id))
               if t.index <= through] if through else []
        try:
            seg = self.db.add_summary(self.key(session_id), text, ids, 1, through or 1)
        except Exception:                     # noqa: BLE001
            return []
        return [seg]

    def add_summary(self, session_id: str, text: str, turn_ids: list[str],
                    from_index: int, to_index: int) -> dict:
        sid = self.key(session_id)
        seg = self.db.add_summary(sid, text, turn_ids, from_index, to_index)
        self._summaries.pop(sid, None)
        return seg

    def merge_summaries(self, session_id: str, segs: list[dict], text: str) -> dict:
        sid = self.key(session_id)
        seg = self.db.merge_summaries(sid, segs, text)
        self._summaries.pop(sid, None)
        return seg

    def summary_turn_ids(self, summary_id: str) -> list[str]:
        """摘要 id → 原文 turn_id（复盘时按摘要找原文用）。"""
        return self.db.summary_turn_ids(summary_id)

    def load_summary(self, session_id: str) -> dict:
        """兼容入口：把分段摘要合成一份"整段"视图。

        老调用方（网页层、巡检、trace）只想问"现在摘要到第几轮了"，
        不该被分段结构逼着改。`segments` / `summary_ids` 里带着分段信息。
        """
        segs = self.load_summaries(session_id)
        if not segs:
            return {"text": "", "through_index": 0, "updated_at": "", "turns": 0,
                    "summary_ids": [], "segments": 0}
        return {
            "text": "\n".join(s.get("text") or "" for s in segs),
            "through_index": max(int(s.get("to_index") or 0) for s in segs),
            "updated_at": segs[-1].get("created_at") or "",
            "turns": sum(int(s.get("turns") or 0) for s in segs),
            "summary_ids": [s.get("summary_id") for s in segs],
            "segments": len(segs),
        }

    def save_summary(self, session_id: str, text: str, through_index: int,
                     turns: int = 0) -> dict:
        """整段覆盖写（兼容旧接口）。新逻辑请用 add_summary 追加分段。"""
        sid = self.key(session_id)
        ids = [t.turn_id for t in self.load_turns(sid) if t.index <= int(through_index)]
        self.db.replace_summaries(sid, redact(text or ""), int(through_index), ids)
        self._summaries.pop(sid, None)
        data = self.load_summary(session_id)
        # summary.json 仍然写一份：老版本代码/人工排查还能直接读到摘要正文
        self.session_dir(session_id, create=True)
        _atomic_write(self._summary_path(session_id), json.dumps({
            "text": redact(text or ""), "through_index": int(through_index),
            "turns": int(turns or len(ids)), "chars": len(text or ""),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, ensure_ascii=False, indent=2))
        return data

    # ------------------------------------------------------------------ 巡检
    def forget_cached(self, session_id: str) -> None:
        """丢掉进程内缓存。**不删文件**——删目录由调用方负责。

        为什么删完文件还要这一步：`_turns`/`_summaries` 是内存缓存，
        文件删掉之后同一进程里仍然能把这份对话读出来、继续当上下文用。
        用户点的是"永久删除"，模型也必须忘掉；否则下一个同名会话会莫名其妙
        "记得"一段已经不存在的对话。
        """
        sid = self.key(session_id)
        self._turns.pop(sid, None)
        self._summaries.pop(sid, None)

    def purge(self, session_id: str) -> None:
        """**永久删除**一场会话：目录 + 关系库里的原文与摘要 + 内存缓存。

        只删目录是不够的——关系库是读路径的主存储，行还在的话，下一次
        `load_turns` 会把已经"删掉"的对话原样读回来（JSONL 回填还会顺手把它
        补回库里）。所以这三样必须一起删。

        路径不放松：`key()` 已经把会话名压成单段，这里再加一道"必须是根目录
        下一层"的校验，越界就什么都不做。
        """
        sid = self.key(session_id)
        self.forget_cached(sid)
        try:
            self.db.purge(sid)
        except Exception:                     # noqa: BLE001
            pass
        d = self.root / sid
        try:
            if d.is_dir() and d.resolve().parent == self.root.resolve():
                shutil.rmtree(d)
        except OSError:
            pass

    def sessions(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir()
                      if p.is_dir() and (p / "turns.jsonl").exists())

    def stats(self, session_id: str) -> dict:
        turns = self.load_turns(session_id)
        summary = self.load_summary(session_id)
        chars = sum(len(t.question) + len(t.answer) + len(t.rag_text) for t in turns)
        return {
            "session_id": session_id,
            "session_key": self.key(session_id),
            "dir": str(self.session_dir(session_id)),
            "turns": len(turns),
            "raw_chars": chars,
            "summary_chars": len(summary.get("text") or ""),
            "summary_segments": int(summary.get("segments") or 0),
            "summary_ids": summary.get("summary_ids") or [],
            "summarized_through": int(summary.get("through_index") or 0),
            "summary_updated_at": summary.get("updated_at") or "",
        }


# --------------------------------------------------------------------- 工具
def _read_jsonl(path: Path) -> list[TurnRecord]:
    turns: list[TurnRecord] = []
    if not path.exists():
        return turns
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            turns.append(TurnRecord.from_dict(json.loads(line)))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue          # 半行/脏行直接跳过，不能因为一行坏了读不出整场会话
    turns.sort(key=lambda t: t.index)
    return turns


def _jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def _atomic_write(path: Path, text: str) -> None:
    """先写临时文件再替换：中途崩溃不会留下半个 JSON。

    临时文件名必须唯一（pid + 线程 + 随机后缀）：网页层是多线程的，两个线程
    写同一个 `xxx.tmp` 时，Windows 上会直接 PermissionError——一个线程还开着它，
    另一个线程要拿它去做 replace。
    """
    tmp = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
