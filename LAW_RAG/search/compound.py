# -*- coding: utf-8 -*-
"""复合问题拆解：一句话问两件事时，拆成两个可独立检索的事实段。

**为什么需要拆**：整句检索时，向量只有一条，语义落在"更像"的那一半上，另一半被挤掉。
实测「离婚时房子怎么分，孩子归谁」：房子那半有《民法典》第 1087 条，孩子那半
（第 1084 条）进不了 Top5。这不是排序问题——两半需要对的是**两条不同的法条**，
一条查询向量表达不了"两个中心"。

**怎么判定复合**（两条，避免误拆）：
  A. 有强连接词（还/又/同时/另外/以及/并且/也）把两个事实段连起来
  B. 两个疑问焦点分属两段（"房子怎么分" / "孩子归谁"）
两种情况都要：段数 ≤ 3、每段 ≥ 4 字。

单疑问词 + 普通逗号**不拆**——那多半是"先陈情后发问"，本质只有一个诉求：
  「劳动合同到期公司不续签，需要支付经济补偿吗」→ 陈情 + 发问，同一件事
  「我和公司签了竞业协议，现在离职了公司不给补偿怎么办」→ 背景 + 发问
拆了会让召回池分裂，反而更差。

单测见 test_compound.py。
"""
import re

# 强连接词：连接两个并列的"事实段"，不是问句内部的连词
CONNECT = r"(?:还|又|同时|另外|以及|并且|而且|加上)"
# 疑问焦点：出现这些词说明这一段在问一件事
FOCUS = r"(怎么|怎样|如何|谁|什么|多少|几|能不能|可不可以|可以吗|要不要|是否|归谁|怎么办|吗|呢)"
# 纯诉求段（"能要什么""怎么办"），没有实体内容，不单独检索
BARE_ASK = re.compile(r"^[能可该应要需想怎如谁什么多少办退赔给还吗呢吧啊，。？\s]{0,10}$")

SPLIT_PUNCT = re.compile(r"[，,；;]")

MAX_PARTS = 3
MIN_LEN = 4


def _segments(q):
    """先按标点切，再把强连接词处切开。"""
    out = []
    for chunk in SPLIT_PUNCT.split(q):
        chunk = chunk.strip()
        if not chunk:
            continue
        # "A还B" / "A又有B" —— 在连接词处切开，连接词留在后段开头会干扰检索，
        # 直接连同前一段的谓语一起切掉（"还把我辞退了" → "把我辞退了"）
        parts = re.split(rf"{CONNECT}", chunk)
        parts = [p.strip(" 的了") for p in parts if p and p.strip(" 的了")]
        out.extend(parts)
    return [p for p in out if p]


def _is_bare_ask(seg):
    """纯诉求段：没有实体内容，只是"能要什么""怎么办"这类收尾问句。"""
    return bool(BARE_ASK.match(seg)) or len(seg) < MIN_LEN


def split(query):
    """返回事实段列表；不是复合问题返回 []。

    返回值只含需要分别检索的**事实段**，收尾的诉求段（"能要什么"）被丢掉——
    它对两半都适用，拼到任何一半都会把两半拉回同一个语义。
    """
    q = (query or "").strip()
    if not q or len(q) < 8:
        return []

    segs = _segments(q)
    if len(segs) < 2:
        return []

    has_connect = bool(re.search(CONNECT, q))
    focus_segs = [s for s in segs if re.search(FOCUS, s)]
    n_focus = len(focus_segs)

    # 判定 A：强连接词 + 至少两段有内容
    # 判定 B：两个疑问焦点落在不同段
    if not (has_connect and len(segs) >= 2) and n_focus < 2:
        return []

    facts = [s for s in segs if not _is_bare_ask(s)]
    # 去重保序
    seen, uniq = set(), []
    for f in facts:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    if not 2 <= len(uniq) <= MAX_PARTS:
        return []
    return uniq
