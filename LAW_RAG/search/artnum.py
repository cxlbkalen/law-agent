# -*- coding: utf-8 -*-
"""条号解析：从条文正文里认出「哪几条是法规自己的条」，跳过交叉引用。

为什么值得单独一个模块
----------------------
切片表里的 first_no / last_no 是从正文里扫「第X条」得到的，但法条正文里到处是引用：
    「……依照本法第四十六条规定处理」
    「……参照刑事诉讼法第三十三条执行」
    「……符合民法典第一百七十二条规定的」
把这些引用当成本法规的条文边界，会造出两种错：
  1. 区间被撑大——《刑法》某片被记成 37~313 条（450 字不可能跨 276 条），
     于是任何条文都"被覆盖"，条号精确查询和条号加成全部失真；
  2. 区间首尾倒挂——正文从第六十四条开始，末尾引了一句第四十六条，元数据就成了 46~64。
实测 3,000 片抽样里 25.5% 的首尾与实际正文对不上，属于必须修的数据缺陷。

判定规则：条文边界前面通常是 句号/分号/换行/括号 或 文本开头；
引用前面则是一个法规名（法、典、条例、规定、解释、办法、细则、通则、规则、决定、
合同、意见、批复、修正案），或书名号。
"""
import re

# 「第X条」标记，中文数字含 〇/零/两。法条里最多到四位（第一千二百六十条）。
ART_RE = re.compile(r"第[一二三四五六七八九十百千零〇两]{1,8}条")

# 条文边界前面正常会出现的字符。中文法条一律在句号/分号/换行/右括号之后另起一条，
# 逗号、顿号后面出现的「第X条」只可能是引用或引用列表的续项——
# 「依照本法第四十九条、第五十一条……」，顿号后的第五十一条就是被漏掉的那种引用。
BOUNDARY_TAIL = ("。", "；", "\n", "）", ")", "”", "！", "？")

_CN_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}


def cn2int(s):
    """中文数字转整数，覆盖法条编号的量级（一 ~ 九千九百九十九）。"""
    if not s:
        return None
    total, section, num = 0, 0, 0
    for ch in s:
        if ch in _CN_DIGIT:
            num = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if num == 0:
                num = 1
            section += num * unit
            num = 0
        else:
            return None
    return total + section + num if (total + section + num) > 0 else None


def is_reference(text, start, look_back=6):
    """这个「第X条」是不是引用别处条文（或引用列表的续项）。"""
    tail = text[max(0, start - look_back):start]
    head = tail.rstrip(" \t\u3000")
    if not head:
        return False                      # 正文开头或换行后，是条文边界
    return head[-1] not in BOUNDARY_TAIL


def articles(text, max_items=64):
    """按正文顺序返回 [(条号文本, 条号数字, 条文正文)]，已剔除引用。"""
    if not text:
        return []
    marks = [m for m in ART_RE.finditer(text) if not is_reference(text, m.start())]
    if not marks:
        return []
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.group(), cn2int(m.group()[1:-1]), text[m.end():end].strip()))
        if len(out) >= max_items:
            break
    return out


def range_of(text):
    """整片正文覆盖的条号区间 (first_no, last_no, first_art, last_art)。

    按正文顺序取首尾，不取 min/max——正文里若有漏网的引用，取 min/max 会把区间撑开，
    而首尾顺序错了正是当前元数据的主要病灶。
    """
    arts = articles(text)
    if not arts:
        return None
    first_txt, first_no, _ = arts[0]
    last_txt, last_no, _ = arts[-1]
    if first_no is None or last_no is None:
        return None
    return first_no, last_no, first_txt, last_txt
