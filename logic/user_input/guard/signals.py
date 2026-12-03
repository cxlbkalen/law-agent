# -*- coding: utf-8 -*-
"""信号召回：词表不再做拦截，只回答一个问题——**哪句话值得送模型判**。

语义变了，命名也跟着变：
    strong  违禁交易 / 黑产的行为句（"哪里买枪""办假证""人肉搜索"）
    weak    法律高频术语（"诈骗""家暴""威胁""敲诈"）

命中只代表"这句话要过审"，不代表违规。真正的判断权在 judge.py。
这样做的代价是每句话多一次模型调用，换来的是不再出现「问后果被当成要渠道」这类误杀。

为什么词表还有用：全量逐句送审太贵也太慢，词表是最便宜的召回器；而且命中词可以
作为提示随句送过去，模型的判断会比裸看原句更准（见 judge.py 的 hints 用法）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .lexicon import LexEntry
from .matcher import TrieMatcher

# 句子边界。逗号不断句——法律事实常一个逗号串到底，切断会丢上下文
_SENT_END = re.compile(r"[。！？!?；;\n]+")
# 超长段落（合同条款、判决书正文）没有句号，按二级标点再切，否则整段送审会把预算吃光
_SOFT_BREAK = re.compile(r"[，,、：:]")
MAX_UNIT = 400          # 单个送审单元的最大字符数


@dataclass(frozen=True)
class Signal:
    word: str
    category: str
    layer: str            # strong / weak
    note: str
    start: int
    end: int

    def to_dict(self) -> dict:
        return {"word": self.word, "category": self.category,
                "layer": self.layer, "note": self.note}


class SignalScanner:
    def __init__(self, entries: list[LexEntry]):
        self.entries = entries
        self.matcher = TrieMatcher([(e.word, e.category, e.note) for e in entries])
        self.by_word: dict[str, list[LexEntry]] = {}
        for e in entries:
            self.by_word.setdefault(e.word, []).append(e)

    def __len__(self) -> int:
        return len(self.matcher)

    def scan(self, text: str) -> list[Signal]:
        out: list[Signal] = []
        for m in self.matcher.find(text):
            entry = self._entry_for(m.pattern)
            layer = entry.layer if entry else "weak"
            category = entry.category if entry else m.category
            note = (entry.note if entry else m.note) or category
            out.append(Signal(word=m.pattern, category=category, layer=layer,
                              note=note, start=m.start, end=m.end))
        return out

    def _entry_for(self, pattern: str) -> LexEntry | None:
        cands = self.by_word.get(pattern)
        if cands:
            return cands[0]
        for e in self.entries:      # 正则词条：命中文本反查
            if e.word.startswith("re:"):
                try:
                    if re.fullmatch(e.word[3:], pattern):
                        return e
                except re.error:
                    continue
        return None


def split_units(text: str, max_len: int = MAX_UNIT) -> list[tuple[int, int]]:
    """把正文切成送审单元，返回 [(start, end)]。

    先按句末标点切，切出来还超长的再按逗号切，仍超长就硬切。
    """
    units: list[tuple[int, int]] = []
    cursor = 0
    for m in _SENT_END.finditer(text):
        if m.start() > cursor:
            units.extend(_split_long(text, cursor, m.start(), max_len))
        cursor = m.end()
    if cursor < len(text):
        units.extend(_split_long(text, cursor, len(text), max_len))
    return [(s, e) for s, e in units if text[s:e].strip()]


def _split_long(text: str, start: int, end: int, max_len: int) -> list[tuple[int, int]]:
    if end - start <= max_len:
        return [(start, end)]
    out: list[tuple[int, int]] = []
    cur = start
    for m in _SOFT_BREAK.finditer(text, start, end):
        if m.end() - cur >= max_len * 0.6:
            out.append((cur, m.end()))
            cur = m.end()
    while end - cur > max_len:
        out.append((cur, cur + max_len))
        cur += max_len
    if cur < end:
        out.append((cur, end))
    return out


def hints_for(text: str, start: int, end: int, signals: list[Signal],
              limit: int = 6) -> list[str]:
    """取落在该单元内的命中词，作为送审提示。"""
    out: list[str] = []
    for s in signals:
        if s.start >= start and s.end <= end and s.word not in out:
            out.append(s.word)
        if len(out) >= limit:
            break
    return out


def sentences_with_signals(text: str, signals: list[Signal],
                           max_len: int = MAX_UNIT) -> list[tuple[str, list[str]]]:
    """只挑有信号的单元，按命中词数量降序。"""
    scored: dict[str, tuple[int, list[str]]] = {}
    for s, e in split_units(text, max_len):
        unit = text[s:e]
        hs = hints_for(text, s, e, signals)
        if not hs:
            continue
        key = unit.strip()
        if len(key) < 2:
            continue
        prev = scored.get(key)
        scored[key] = ((prev[0] + 1 if prev else 1), hs)
    ranked = sorted(scored.items(), key=lambda kv: -kv[1][0])
    return [(k, v[1]) for k, v in ranked]


def summarize(signals: list[Signal]) -> dict:
    cats: dict[str, int] = {}
    for s in signals:
        cats[s.category] = cats.get(s.category, 0) + 1
    return {"total": len(signals), "layers": {l: sum(1 for s in signals if s.layer == l)
                                              for l in ("strong", "weak")},
            "categories": cats}
