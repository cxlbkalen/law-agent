# -*- coding: utf-8 -*-
"""三道引用闸 + 出口终检。全部是纯函数，零 IO，不 import 任何 LLM。

为什么闸门要夹在 Agent 之间，而不是最后统一扫一遍
------------------------------------------------
幻觉在互辩链条里会**放大**：反方看到正方一条编造的条文，会顺着它攻击；
裁判看到两边都"有引用"，会以为争议已有着落。等到最后再扫，
被污染的攻击点与争议点已经改变了整棵论证的形状，删掉也补不回来。
所以每传一手之前先过滤：

    Claim  ──①裁掉无据论点──►  Challenger
    Rebuttal ─②按严重度分流──►  Judge
    Adjudication ─③剔掉无据争议点──► converge
    最终答案 ──④条号必须映射回 Hit──► 用户

②的分流规则值得单说：**不可信的强攻击比没有更危险**。
一条"致命"级攻击若引用了不存在的条文，它会直接改变裁判对争议点的排序，
所以致命的、重大的，引用不可核就整条丢弃；轻微的攻击留着但标 `verified=False`，
因为它本来只是提示性的。

① 与 ③ 一律"引用不可核就丢"，不设例外：论点与争议点的价值完全建立在其依据上。
"""
from __future__ import annotations

import re
from dataclasses import replace

from .types import Adjudication, Attack, Claim, Rebuttal, SEVERITIES

# 只有致命/重大需要硬依据；轻微允许"无据但提示"
_HARD_SEVERITIES = ("致命", "重大")


# --------------------------------------------------------------------- ① 正方
def verify_claim(claim: Claim | None, hit_ids) -> tuple[Claim | None, int]:
    """丢弃引用不在 hits 里的论点。

    返回 (清洗后的 Claim, 丢弃条数)。全部被丢时返回 arguments 为空的 Claim，
    由调用方判定"整体降级"——不在这里抛异常，闸门只管筛。
    """
    if claim is None:
        return None, 0
    valid = set(hit_ids or ())
    kept = [a for a in claim.arguments if (a.cited_hit_id or "").strip() in valid]
    return replace(claim, arguments=kept), len(claim.arguments) - len(kept)


# --------------------------------------------------------------------- ② 反方
def verify_rebuttal(rebuttal: Rebuttal | None, hit_ids,
                    *, n_arguments: int = 0) -> tuple[Rebuttal | None, int]:
    """按严重度分流：强攻击必须有可核引用，弱攻击允许无据但标记。

    `target_argument_idx` 越界的攻击也丢——它指向一个不存在的论点，
    裁判拿到这种攻击会把它当成"打到了某个点"，实际什么也没打到。
    """
    if rebuttal is None:
        return None, 0
    valid = set(hit_ids or ())
    kept: list[Attack] = []
    dropped = 0
    for a in rebuttal.attacks:
        idx = int(a.target_argument_idx)
        if idx < 0 or (n_arguments and idx >= n_arguments):
            dropped += 1
            continue
        cid = (a.cited_hit_id or "").strip()
        ok = cid in valid
        if ok:
            kept.append(replace(a, verified=True))
        elif a.severity in _HARD_SEVERITIES:
            dropped += 1          # 不可信的强攻击：宁可没有
        else:
            kept.append(replace(a, verified=False))
    return replace(rebuttal, attacks=kept), dropped


# --------------------------------------------------------------------- ③ 裁判
def verify_adjudication(adj: Adjudication | None,
                        hit_ids) -> tuple[Adjudication | None, int]:
    """争议点的引用集合与 hits 无交集就剔除。

    没有这条闸，"争议焦点"会退化成模型的自由发挥：它可以把任何分歧
    包装成一个焦点，而用户没法分辨哪一条有法条支撑。
    """
    if adj is None:
        return None, 0
    valid = set(hit_ids or ())
    kept = [p for p in adj.disputed_points
            if valid & {str(x).strip() for x in (p.cited_hit_ids or [])}]
    return replace(adj, disputed_points=kept), len(adj.disputed_points) - len(kept)


def has_banned_phrase(adj: Adjudication | None, banned) -> str:
    """裁判越界（给概率、判谁对）时返回命中的那个词，否则空串。"""
    if adj is None:
        return ""
    haystack = " ".join(
        [*adj.agreed_facts, *adj.unresolved,
         *[p.description for p in adj.disputed_points],
         *[p.advocate_view for p in adj.disputed_points],
         *[p.challenger_view for p in adj.disputed_points]]
    )
    for word in banned or ():
        if word and word in haystack:
            return str(word)
    return ""


# --------------------------------------------------------------------- ④ 出口
_CITE = re.compile(r"《([^》]{2,40})》\s*第([0-9一二三四五六七八九十百千零〇两]{1,8})条")
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
# 替换词必须是一句通顺的自然中文，不能是方括号占位符——
# 占位符直接吐给用户是产品事故。用"一般性法律规则"既不伪装成精确法条，
# 又能让句子读得通；完整的核实提示集中到末尾说明段，见 _UNVERIFIED_NOTE。
_UNVERIFIED = "一般性法律规则"
_UNVERIFIED_NOTE = (
    "> 提示：上文涉及的部分具体条文未能与本次检索结果精确核对，相关分析按通用法律框架表述；"
    "如需确认准确条号与适用，建议咨询执业律师或自行核对现行法规原文。"
)


def cn_number(text: str) -> int | None:
    """把"五十""二十七""50""一百二十"都归一成整数。认不出返回 None。

    法条编号是中文与阿拉伯数字混写的重灾区（模型常写"第50条"），
    不归一就没法做"条号是否真的检索到过"这种判断。
    """
    s = (text or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = 0
    num = 0
    for ch in s:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            total += (num or 1) * unit
            num = 0
        else:
            return None
    return total + num


# 条号正则：兼容「第三十八条」「第38条」「第三十六条至第三十八条」。
# 注意 cn_number() 只认纯数字/纯中文数字，认不了带「第」「条」的完整写法；
# 直接把它套在 Hit.article 上会永远得到 None（历史 bug），必须先剥壳。
_NUM = r"[0-9" + "".join(_CN_DIGITS) + "".join(_CN_UNITS) + r"]{1,8}"
_ARTICLE = re.compile(r"第\s*(" + _NUM + r")\s*条")
_ARTICLE_RANGE = re.compile(r"第\s*(" + _NUM + r")\s*条\s*(?:至|到|[-—~～])\s*第?\s*(" + _NUM + r")\s*条?")


def article_span(text: str) -> tuple[int, int] | None:
    """把条号字段归一成闭区间。认不出返回 None（调用方退回只比法名）。

    Hit 的 article 常是「第三十八条」或「第三十六条至第三十八条」——
    索引库里就是这么存的，所以范围必须支持：答案引第三十七条时，
    命中「第三十六条至第三十八条」应当算查到了。
    """
    s = str(text or "")
    m = _ARTICLE_RANGE.search(s)
    if m:
        a, b = cn_number(m.group(1)), cn_number(m.group(2))
        if a is not None and b is not None:
            return (min(a, b), max(a, b))
    m = _ARTICLE.search(s)
    if m:
        n = cn_number(m.group(1))
        if n is not None:
            return (n, n)
    n = cn_number(s)            # 纯数字或纯中文数字（"38" / "三十八"）
    return (n, n) if n is not None else None


def _norm_title(title: str) -> str:
    t = (title or "").strip()
    t = t.replace("中华人民共和国", "").replace("《", "").replace("》", "")
    return t.strip()


def _title_match(a: str, b: str) -> bool:
    na, nb = _norm_title(a), _norm_title(b)
    if not na or not nb:
        return False
    return na == nb or na in nb or nb in na


def sanitize_answer_citations(answer: str, hits) -> tuple[str, int]:
    """出口终检：答案里每个《法规》第N条都必须能映射回一条 Hit。

    映射不上的**不删句子**，只把引用改成一个明确的待核标记——
    直接删会把句子改得不通顺，而留着原样等于把编造的条号交给用户。
    返回 (改写后的答案, 被改写的引用数)。
    """
    if not answer:
        return answer, 0
    # span 是闭区间 (起, 止)。单一「第三十八条」就是 (38, 38)。
    index: list[tuple[str, tuple[int, int] | None]] = []
    for h in hits or ():
        article = getattr(h, "article", "") or ""
        title = getattr(h, "title", "") or ""
        # 条号字段拿不到时再退到标题——很多 Hit 把条号直接拼在标题里
        index.append((title, article_span(article) or article_span(title)))
    # 注意：这里**不能**"没有命中就直接返回原文"。
    # 零命中恰恰是最该检的场景——一条依据都没检索到，答案里出现的任何条号
    # 都是无据的。早退等于把最危险的那一轮放过去了。
    changed = 0

    def repl(m: re.Match) -> str:
        nonlocal changed
        title, art = m.group(1), cn_number(m.group(2))
        for h_title, h_span in index:
            if not _title_match(title, h_title):
                continue
            # 只有解析失败的条号（art/h_span 为 None）才退回"同名即通过"。
            # 两边都能解析时必须比对条号：同一部法里检索到第38条，
            # 绝不意味着答案里写第87条也有出处。
            if art is None or h_span is None or h_span[0] <= art <= h_span[1]:
                return m.group(0)
        changed += 1
        return _UNVERIFIED

    new = _CITE.sub(repl, answer)
    if changed:
        # 句中用自然短语保证通顺，完整核实提示集中到末尾说一次，
        # 避免长文案在正文里重复出现 N 次，也绝不向用户吐方括号占位符。
        new = new.rstrip() + "\n\n" + _UNVERIFIED_NOTE
    return new, changed


# --------------------------------------------------------------------- 工具
def normalize_severity(value: str) -> str:
    v = str(value or "").strip()
    return v if v in SEVERITIES else "重大"
