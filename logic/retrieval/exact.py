# -*- coding: utf-8 -*-
"""强实体精确条文旁路：法名 + 条号 → SQLite 直查原文。

这不是查询改写，也不是检索增强。它只处理一种非常确定的输入：

    用户明确写出了法规名和条号，例如「《民法典》第五百七十七条」、
    「宪法第一条」或「民法典577条」。

这类问题不需要 BM25、不需要向量、不需要 Rerank，更不需要 planner 把它拆成
三四个子任务。实测 rt-001 走了完整链路花了 78.2 秒，而目标条文按条号直查
只有一次 SQLite 查询。这里把这条确定性路径显式做出来。

设计边界
--------
1. 只认「法名 + 条号」。光有「第五百七十七条」但没说哪部法，不走旁路，
   因为不同法律的条号会撞车，误判比慢严重。
2. 不改 embedding、不碰向量索引、不重建任何库文件。
3. 返回的是标准 RetrievalResult，后续上下文层与引用终检完全复用。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_UNITS = {"十": 10, "百": 100, "千": 1000}

_LAW_ALIASES = {
    "民法典": "中华人民共和国民法典",
    "刑法": "中华人民共和国刑法",
    "宪法": "中华人民共和国宪法",
    "劳动合同法": "中华人民共和国劳动合同法",
    "劳动争议调解仲裁法": "中华人民共和国劳动争议调解仲裁法",
    "治安管理处罚法": "中华人民共和国治安管理处罚法",
    "道路交通安全法": "中华人民共和国道路交通安全法",
    "消费者权益保护法": "中华人民共和国消费者权益保护法",
    "物权法": "中华人民共和国物权法",
    "合同法": "中华人民共和国合同法",
    "侵权责任法": "中华人民共和国侵权责任法",
}

_ARTICLE_RE = re.compile(r"(?:第)?([一二三四五六七八九十百千零〇两0-9]+)条")
_LAW_RE = re.compile(r"《([^》]{2,80})》")
# 无书名号时，只认这些明确法名；裸条号仍然不旁路。
_BARE_LAW_ALIASES = tuple(sorted(_LAW_ALIASES, key=len, reverse=True))
# 未在别名表里的常见法名，例如「行政处罚法第三十三条」。
# 负向 lookbehind 防止把「根据宪法」里的「根据宪法」整段当法名。
_GENERIC_LAW_RE = re.compile(
    r"(?<!根据)(?<!依据)(?<!按照)([\u4e00-\u9fa5]{2,30}(?:法|条例|规定|解释|通则))")


@dataclass(frozen=True)
class StrongArticle:
    """一条确定性很强的条文查询。"""

    law: str
    number: int
    label: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.law, self.number)


def cn2int(text: str) -> int:
    """把中文条号转成整数。支持阿拉伯数字与常见的中文计数写法。"""
    s = str(text or "").strip()
    if not s:
        return 0
    if s.isdigit():
        return int(s)
    total = 0
    section = 0
    number = 0
    for ch in s:
        if ch in _DIGITS:
            number = _DIGITS[ch]
        elif ch in _UNITS:
            unit = _UNITS[ch]
            section += (number or 1) * unit
            number = 0
        elif ch in ("零", "〇"):
            number = 0
    return total + section + number


def canonical_law(name: str) -> str:
    """把用户写法归一到库里的正式法名。"""
    s = str(name or "").strip()
    if not s:
        return ""
    if s.startswith("中华人民共和国"):
        return s
    for alias, full in _LAW_ALIASES.items():
        if alias in s:
            return full
    # 「行政处罚法」这类 uncatalogued 简称：默认补成国家法律正式名。
    # 地方法规不补前缀，避免把「北京市 xxx 条例」误写成国家法。
    if s.endswith("法") and not any(
            w in s for w in ("省", "市", "区", "县", "自治区", "自治州")):
        return "中华人民共和国" + s
    return s


def parse_strong_article(text: str) -> StrongArticle | None:
    """识别「法名 + 条号」。识别不了就返回 None，绝不猜。

    两种形态都认：
        《民法典》第五百七十七条
        宪法第一条 / 民法典577条

    仍然不认裸条号（「第五百七十七条」），因为不同法律条号会撞车。
    """
    s = str(text or "").strip()
    if not s:
        return None
    names = list(_LAW_RE.findall(s))
    if not names:
        # 没写书名号时：先认已知法名，再认「某某法/条例/规定/解释」这种常见形态。
        # 取最长匹配，避免「劳动合同法」被切成「合同法」。
        names = [a for a in _BARE_LAW_ALIASES if a in s]
        if not names:
            names = _GENERIC_LAW_RE.findall(s)
    if not names:
        return None
    m = _ARTICLE_RE.search(s)
    if not m:
        return None
    number = cn2int(m.group(1))
    if number <= 0:
        return None
    law = canonical_law(names[0])
    if not law:
        return None
    raw = m.group(0)
    label = raw if raw.startswith("第") else f"第{m.group(1)}条"
    return StrongArticle(law=law, number=number, label=label)


def slice_article(text: str, article_label: str) -> str:
    """从 chunk 中切出目标条，避免把前后相邻条文一起塞给模型。"""
    body = (text or "").strip()
    label = (article_label or "").strip()
    if not body or not label:
        return body
    m = re.search(re.escape(label), body)
    if not m:
        return body
    tail = body[m.end():]
    nxt = _ARTICLE_RE.search(tail)
    if nxt:
        return (label + tail[:nxt.start()]).strip()
    return (label + tail).strip()
