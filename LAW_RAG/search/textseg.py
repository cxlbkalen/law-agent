# -*- coding: utf-8 -*-
"""检索侧公用分词：索引与查询必须用同一套词典，否则 BM25 匹配不上。

索引时用 seg()，查询时用 seg_query()。两者共用 lexicon.json 里的领域词，
保证"不满两周岁""建筑物区分所有权"这类术语不会被切碎。
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LEXICON = os.path.join(HERE, "lexicon.json")

_jieba = None
_stop = set()


def init(lexicon_path=None):
    """加载领域词到 jieba，返回 (jieba, stopwords)。进程内只需调一次。"""
    global _jieba, _stop
    if _jieba is not None:
        return _jieba, _stop

    import jieba
    jieba.setLogLevel(60)

    path = lexicon_path or LEXICON
    with open(path, encoding="utf-8") as fh:
        lx = json.load(fh)
    _stop = set(lx["stopwords"])

    words = set()
    for v in lx["colloquial"].values():
        words.update(v.split())
    words.update(lx["law_alias"].keys())
    for w in words:
        if len(w) >= 2:
            # tag 必须指定，否则默认 x 词性，posseg 侧会被过滤
            jieba.add_word(w, freq=100000, tag="n")

    _jieba = jieba
    return _jieba, _stop


def seg(text):
    """索引侧切分：jieba 精确模式，用空格连接。"""
    jb, _ = init()
    if not text:
        return ""
    toks = [t for t in jb.cut(text) if t.strip() and not re.fullmatch(r"\s+", t)]
    return " ".join(toks)


def seg_query(text):
    """查询侧切分：精确模式 + 去停用词与单字噪声。"""
    jb, stop = init()
    if not text:
        return []
    out = []
    for t in jb.cut(text):
        t = t.strip()
        if len(t) < 2 or t in stop or re.fullmatch(r"[0-9]+", t):
            continue
        if t not in out:
            out.append(t)
    return out


def to_match_expr(words, mode="or"):
    """把词列表拼成 FTS5 MATCH 表达式。词内特殊字符要转义成短语。"""
    if not words:
        return ""
    parts = []
    for w in words:
        w = w.replace('"', "")
        parts.append(f'"{w}"')
    return (" OR " if mode == "or" else " AND ").join(parts)
