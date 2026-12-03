# -*- coding: utf-8 -*-
"""多模式串匹配（Aho-Corasick）+ 抗混淆归一。

为什么要 AC 而不是 `for word in words: if word in text`
----------------------------------------------------
词表上万条时，逐词 `in` 是 O(词表 × 文本)，一轮 5000 字的输入要跑几十万次子串查找；
AC 是一次扫描 O(文本长度)，加词表只影响内存。

为什么要先归一
--------------
用户在敏感词里塞空格、全角、零宽字符是常规操作（"杀 人"、"杀\u200b人"、"杀·人"）。
所以匹配跑在"折叠视图"上：NFKC + 小写 + 去掉空白/零宽/中性分隔符。折叠时同步记录
每个折叠字符对应原文的下标，命中后能精确还原成原文区间，用于高亮与打码。
"""
from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass

# 折叠视图里丢弃的字符：空白、零宽、以及常被用来切断词的中性符号
_DROP = set(" \t\n\r\f\v\u00a0\u3000\u200b\u200c\u200d\u2060\ufeff\u00ad"
            "·・•.．-—_~～|/\\*＊`'\"“”‘’^")
_DROP_ORDS = {ord(c) for c in _DROP}


def fold(text: str) -> tuple[str, list[int]]:
    """返回 (折叠文本, 折叠下标 -> 原文下标)。"""
    buf: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text or ""):
        if ch in _DROP or ord(ch) in _DROP_ORDS:
            continue
        n = unicodedata.normalize("NFKC", ch).lower()
        if not n:
            continue
        for c in n:
            if c in _DROP or ord(c) in _DROP_ORDS:
                continue
            buf.append(c)
            idx.append(i)
    return "".join(buf), idx


def fold_text(text: str) -> str:
    return fold(text)[0]


@dataclass(frozen=True)
class Match:
    start: int          # 原文起点（含）
    end: int            # 原文终点（不含）
    pattern: str        # 命中的词条
    category: str = ""
    note: str = ""
    rule: str = "word"  # word / regex

    @property
    def length(self) -> int:
        return self.end - self.start


class TrieMatcher:
    """词面匹配器。词条在构造时折叠，输入也折叠，两侧口径一致。"""

    def __init__(self, entries: list[tuple[str, str, str]]):
        """entries: [(词条, 类别, 备注)]，词条里的空格会被折叠掉。"""
        self._goto: list[dict[str, int]] = [{}]
        self._fail: list[int] = [0]
        self._out: list[list[tuple[str, str, str, int]]] = [[]]
        self._pending: list[tuple[str, str, str]] = []
        self._regexes: list[tuple[re.Pattern, str, str]] = []
        self._words: list[str] = []

        for pat, cat, note in entries:
            if not pat:
                continue
            if pat.startswith("re:"):
                try:
                    self._regexes.append((re.compile(pat[3:]), cat, note))
                except re.error:
                    continue
                continue
            f = fold_text(pat)
            if not f:
                continue
            self._add(f, cat, note)
            self._words.append(f)
        self._build()
        self.max_len = max((len(w) for w in self._words), default=0)

    # ------------------------------------------------------------------
    def _add(self, pat: str, cat: str, note: str) -> None:
        node = 0
        for ch in pat:
            nxt = self._goto[node].get(ch)
            if nxt is None:
                self._goto.append({})
                self._fail.append(0)
                self._out.append([])
                nxt = len(self._goto) - 1
                self._goto[node][ch] = nxt
            node = nxt
        self._out[node].append((pat, cat, note, len(pat)))

    def _build(self) -> None:
        q: deque[int] = deque()
        for ch, n in self._goto[0].items():
            self._fail[n] = 0
            q.append(n)
        while q:
            r = q.popleft()
            for ch, n in self._goto[r].items():
                q.append(n)
                f = self._fail[r]
                while f and ch not in self._goto[f]:
                    f = self._fail[f]
                self._fail[n] = self._goto[f].get(ch, 0)
                if self._fail[n] != n:
                    self._out[n] = self._out[n] + self._out[self._fail[n]]

    # ------------------------------------------------------------------
    def find(self, text: str) -> list[Match]:
        if not text:
            return []
        folded, idx = fold(text)
        hits: list[Match] = []
        if folded and self.max_len:
            node = 0
            goto, fail, out = self._goto, self._fail, self._out
            for i, ch in enumerate(folded):
                while node and ch not in goto[node]:
                    node = fail[node]
                node = goto[node].get(ch, 0)
                for pat, cat, note, plen in out[node]:
                    st = i + 1 - plen
                    if st < 0:
                        continue
                    hits.append(Match(idx[st], idx[i] + 1, pat, cat, note))

        for rx, cat, note in self._regexes:
            for m in rx.finditer(text):
                if m.end() > m.start():
                    hits.append(Match(m.start(), m.end(), m.group(0), cat, note, rule="regex"))

        return resolve_overlaps(hits)

    def __len__(self) -> int:
        return len(self._words) + len(self._regexes)


def resolve_overlaps(hits: list[Match]) -> list[Match]:
    """同一段文字被多个词条命中时，保留最长的那条（"卖枪" 优于 "枪"）。"""
    if not hits:
        return []
    hits = sorted(hits, key=lambda m: (m.start, -m.length))
    out: list[Match] = []
    for h in hits:
        if out and h.start < out[-1].end:
            if h.length > out[-1].length and h.start == out[-1].start:
                out[-1] = h
            continue
        out.append(h)
    return out


_SENT_END = re.compile(r"[。！？!?；;\n]")


def sentence_bounds(text: str, start: int, end: int, pad: int = 0) -> tuple[int, int]:
    """取命中位置所在的句子区间，用于上下文判断与展示。"""
    left = 0
    for m in _SENT_END.finditer(text, 0, start):
        left = m.end()
    m = _SENT_END.search(text, end)
    right = m.end() if m else len(text)
    left = max(0, left - pad)
    right = min(len(text), right + pad)
    return left, right


def mask(text: str, spans: list[tuple[int, int]], ch: str = "＊") -> str:
    """把命中区间替换成掩码，保留长度以便对账。"""
    if not spans:
        return text
    out, cur = [], 0
    for s, e in sorted(spans):
        if s < cur:
            continue
        out.append(text[cur:s])
        out.append(ch * max(1, e - s))
        cur = e
    out.append(text[cur:])
    return "".join(out)
