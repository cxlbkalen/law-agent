# -*- coding: utf-8 -*-
"""去重与重复提问检测。

三件事，别混在一起：
1. 句内去重    同一条消息里整段被粘贴两遍 → 在 normalize.dedup_paragraphs 做
2. 附件去重    同一个文件传两次 → 在 attachments.load_attachments 按 sha256 做
3. 跨轮去重    这一轮问的和前几轮问的是不是同一件事 → 在这个模块做

第 3 件事为什么要单独做：用户经常反复粘贴同一份合同、反复问同一个问题（尤其在
电话/微信渠道），下游每问一次就跑一遍混合检索 + 重排，CPU 上要好几秒。识别出来
之后可以直接复用上一轮的检索结果，或者提示"这个问题你刚问过"。

三种关系要分开：
    duplicate       内容完全相同（抹平空白标点后一致）
    near_duplicate  高度相似（SimHash 汉明距离小，或字二元组 Jaccard 高）
    refinement      新内容包含了上一轮的全部内容并做了补充（追问细化，不是重复）
区分 refinement 很重要——它恰恰是需要正常处理的那种输入。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import clean_text, fingerprint, norm_body, overlap_coef, shingles
from .types import DedupResult


def simhash(text: str, bits: int = 64) -> int:
    """字符三元组 SimHash。不依赖分词，中文短文本表现比词级稳定。"""
    toks = shingles(text, 3)
    if not toks:
        return 0
    v = [0] * bits
    for t in toks:
        h = int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big")
        for i in range(bits):
            v[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(bits):
        if v[i] > 0:
            out |= 1 << i
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


@dataclass
class TurnRecord:
    turn_id: str
    ts: float
    fp: str
    simhash: int
    text: str
    mode: str = "text"

    def to_json(self) -> str:
        return json.dumps({"turn_id": self.turn_id, "ts": self.ts, "fp": self.fp,
                           "simhash": self.simhash, "mode": self.mode,
                           "text": self.text}, ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "TurnRecord":
        return TurnRecord(turn_id=d.get("turn_id", ""), ts=float(d.get("ts") or 0),
                          fp=d.get("fp", ""), simhash=int(d.get("simhash") or 0),
                          text=d.get("text", ""), mode=d.get("mode", "text"))


def _safe_id(session_id: str) -> str:
    s = re.sub(r"[^0-9A-Za-z_.-]", "_", session_id or "default")
    return s[:80] or "default"


class SessionStore:
    """会话历史落盘：一条一轮，JSONL 追加写。进程重启不掉记忆。"""

    def __init__(self, root: str | Path, max_text_chars: int = 8000):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_text_chars = max_text_chars

    def path(self, session_id: str) -> Path:
        return self.root / f"{_safe_id(session_id)}.jsonl"

    def load(self, session_id: str, limit: int = 50) -> list[TurnRecord]:
        p = self.path(session_id)
        if not p.exists():
            return []
        out: list[TurnRecord] = []
        try:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(TurnRecord.from_dict(json.loads(line)))
                    except (json.JSONDecodeError, ValueError):
                        continue
        except OSError:
            return []
        return out[-limit:]

    def append(self, session_id: str, rec: TurnRecord) -> None:
        from lca_core.redact import redact
        # 指纹/相似度用原文算（判定质量不能下降），落盘只留脱敏后的正文。
        # 这是长期留存的输入历史，和 trace / memory 走同一套脱敏口径。
        rec = TurnRecord(turn_id=rec.turn_id, ts=rec.ts, fp=rec.fp,
                         simhash=rec.simhash,
                         text=redact((rec.text or "")[: self.max_text_chars]),
                         mode=rec.mode)
        try:
            with self.path(session_id).open("a", encoding="utf-8") as fh:
                fh.write(rec.to_json() + "\n")
        except OSError:
            pass

    def clear(self, session_id: str) -> None:
        p = self.path(session_id)
        if p.exists():
            p.unlink()


class Deduplicator:
    def __init__(self, settings=None, store: SessionStore | None = None):
        from lca_core.config import get_settings
        self.settings = settings or get_settings()
        self.store = store or SessionStore(self.settings.session_dir)

    # ------------------------------------------------------------------
    def check(self, session_id: str, turn_id: str, text: str,
              intra_paragraphs: int = 0, intra_attachments: int = 0,
              exclude_turns: set[str] | None = None) -> DedupResult:
        body = clean_text(text)
        norm = norm_body(body)
        fp = fingerprint(body)
        sh = simhash(body)
        res = DedupResult(status="new", text=body,
                          intra_paragraphs=intra_paragraphs,
                          intra_attachments=intra_attachments)

        # 太短的内容不值得判定（"好的""谢谢""在吗"）
        if len(norm) < 6:
            res.trace.append(f"内容过短（{len(norm)} 字），不做重复判定")
            return res

        history = self.store.load(session_id, self.settings.dedup_history_turns)
        skip = set(exclude_turns or ()) | {turn_id}
        best: tuple[float, TurnRecord] | None = None

        for rec in reversed(history):
            if rec.turn_id in skip or not rec.text:
                continue
            norm_old = norm_body(rec.text)
            # 1) 完全相同
            if rec.fp == fp:
                res.status, res.similarity = "duplicate", 1.0
                self._fill(res, rec)
                res.trace.append(f"与第 {rec.turn_id} 轮内容完全一致")
                return res
            # 2) 追问细化：上一轮的话被完整包含进新输入，且新输入更长
            if len(norm_old) >= 8 and norm_old in norm and len(norm) >= len(norm_old) * 1.15:
                res.status = "refinement"
                res.similarity = round(len(norm_old) / max(1, len(norm)), 3)
                self._fill(res, rec)
                res.trace.append(f"在上一轮（{rec.turn_id}）基础上补充了信息，判为追问细化")
                return res
            # 3) 近似重复
            if len(norm) >= self.settings.dedup_min_chars and len(norm_old) >= 8:
                h = hamming(sh, rec.simhash)
                ov = overlap_coef(shingles(body), shingles(rec.text))
                sim = max(1 - h / 64, ov)
                if h <= self.settings.dedup_near_hamming or ov >= self.settings.dedup_near_overlap:
                    res.trace.append(
                        f"与第 {rec.turn_id} 轮近似：汉明 {h}，重叠系数 {ov:.2f}")
                    if best is None or sim > best[0]:
                        best = (sim, rec)

        if best is not None:
            res.status = "near_duplicate"
            res.similarity = round(best[0], 3)
            self._fill(res, best[1])
            return res

        res.trace.append(f"历史 {len(history)} 轮内未发现重复")
        return res

    # ------------------------------------------------------------------
    def remember(self, session_id: str, turn_id: str, text: str, mode: str = "text") -> None:
        body = clean_text(text)
        if not body:
            return
        self.store.append(session_id, TurnRecord(
            turn_id=turn_id, ts=time.time(), fp=fingerprint(body),
            simhash=simhash(body), text=body, mode=mode))

    @staticmethod
    def _fill(res: DedupResult, rec: TurnRecord) -> None:
        res.matched_turn = rec.turn_id
        res.matched_snippet = (rec.text or "")[:160]
        res.matched_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec.ts or 0))
