# -*- coding: utf-8 -*-
"""咨询类型：科普提问 vs 真实案件咨询。

为什么必须分开
--------------
同一个模板套两种问题，结果是两头不讨好：

    用户：杀人犯法吗
    系统：……仅凭这句话还无法判断。 ## 需要你补充：事发时间、地点、双方关系、
          伤情程度、是否报警、是否鉴定、对方身份、你希望达到什么结果……

用户只是想确认一条规则，系统却要求他填一张案情表。反过来，真的遇到事的人
（"我朋友昨天在酒吧被人打了，现在住院"），最需要的恰恰是那串事实清单。

而现在的规划提示词里写着"案情关键信息缺失就安排一个 clarify 任务"——
它对每个短问题都成立，于是每个短问题都长出同一个"补充清单"尾巴。

怎么判（可复算的加分/扣分，不调模型）
------------------------------------
分三组信号，加起来过阈值就是案件：

    第一人称           我 / 我们 / 咱                        +2
    具体他人           对方 / 房东 / 老板 / 商家 / 邻居 …      +2
    具体时间           昨天 / 上周 / 上个月 / 去年 …           +2
    具体金额           3000元 / 5 万                          +2
    已发生动作         被X / X了 / 已经 / 后来                 +2
    第一人称+已发生    两者同现再加                          +2
    纯规则问法         犯法吗 / 判几年 / 什么罪 / 区别 / 要件   -3

阈值 3。**默认偏向科普**，因为两种误判的代价不对称：
判成科普最多少问一句（答复照样给出完整规则和依据），
判成案件却会让用户对着一张表发懵。

放在这里而不是提示词里：这是路由，不是写作风格。路由必须可单测、可复现，
同一个问题重放十次都是同一个结论。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MODE_KNOWLEDGE = "knowledge"
MODE_CASE = "case"

THRESHOLD = 3

_FIRST_PERSON = ("我", "咱", "俺")
_OTHERS = ("对方", "房东", "租客", "老板", "商家", "卖家", "买家", "邻居", "同事",
           "前夫", "前妻", "老公", "老婆", "丈夫", "妻子", "儿子", "女儿", "父亲",
           "母亲", "爸妈", "父母", "他", "她", "公司", "物业", "中介", "司机")
_TIME = ("昨天", "前天", "今天", "刚才", "刚刚", "上周", "上个星期", "上个月", "上月",
         "去年", "今年", "前几天", "前两天", "月初", "月底", "年初", "年底", "当时",
         "那天", "事发")
_AMOUNT = re.compile(r"(?:\d+(?:\.\d+)?|[一二三四五六七八九十百千万两]{1,6})\s*"
                     r"(?:元|块钱|块|万元|万|千元|千)")
_DONE = ("被", "了", "已经", "后来", "结果", "现在", "目前", "最后")

# 只在"第一人称 + 这件事"同现时才算案件事实：离婚、辞退、被欠钱……
# 单独出现时（"离婚需要什么材料"）反而是科普，所以不能单独加分。
_LIFE_EVENT = ("离婚", "退婚", "辞退", "开除", "辞职", "欠", "借", "撞", "受伤",
               "住院", "被骗", "被辞", "工伤", "车祸", "漏水", "砸", "打伤")

# 纯规则问法：问的是"法律怎么规定"，不是"我这事怎么办"
_RULE_ASK = ("犯法吗", "违法吗", "合法吗", "是不是犯罪", "算不算犯罪", "算不算违法",
             "构成什么罪", "是什么罪", "什么罪", "判几年", "会怎么判", "怎么判",
             "量刑", "法律规定", "法律怎么规定", "有什么区别", "区别在哪", "区别是什么",
             "构成要件", "要件", "是否有效", "有效吗", "有法律效力吗", "会不会坐牢",
             "一般判", "怎么处理", "什么后果", "哪些情形", "有几种")


@dataclass
class ModeVerdict:
    mode: str = MODE_KNOWLEDGE
    score: int = 0
    reason: str = ""
    signals: list[str] = field(default_factory=list)

    @property
    def is_case(self) -> bool:
        return self.mode == MODE_CASE

    def to_dict(self) -> dict:
        return {"mode": self.mode, "score": self.score,
                "reason": self.reason, "signals": list(self.signals)}


def detect_consult_mode(text: str) -> ModeVerdict:
    """判"在问规则"还是"在讲自己的事"。纯函数，不依赖模型与上下文。"""
    s = re.sub(r"\s+", "", str(text or ""))
    v = ModeVerdict()
    if not s:
        v.reason = "空文本，按科普处理"
        return v

    score = 0
    hits: list[str] = []

    first = _first_hit(s, _FIRST_PERSON)
    done = _first_hit(s, _DONE)
    if first:
        score += 2
        hits.append(f"第一人称「{first}」")
    other = _first_hit(s, _OTHERS)
    if other:
        score += 2
        hits.append(f"具体主体「{other}」")
    when = _first_hit(s, _TIME)
    if when:
        score += 2
        hits.append(f"时间「{when}」")
    money = _AMOUNT.search(s)
    if money:
        score += 2
        hits.append(f"金额「{money.group(0)}」")
    if done and (first or other):
        score += 2
        hits.append(f"已发生「{done}」")
    if first and done:
        score += 2
        hits.append("第一人称+已发生")
    event = _first_hit(s, _LIFE_EVENT) if first else ""
    if event:
        score += 2
        hits.append(f"我的事「{event}」")

    rule = _first_hit(s, _RULE_ASK)
    if rule:
        score -= 3
        hits.append(f"规则问法「{rule}」")

    v.score, v.signals = score, hits
    v.mode = MODE_CASE if score >= THRESHOLD else MODE_KNOWLEDGE
    v.reason = "；".join(hits) or "没有任何案件事实标记"
    return v


def _first_hit(text: str, words: tuple[str, ...]) -> str:
    for w in words:
        if w in text:
            return w
    return ""


def mode_brief(v: ModeVerdict) -> str:
    """一行 trace：看得出判成什么、凭什么。"""
    tag = "案件" if v.is_case else "科普"
    return f"咨询类型：{tag}（分 {v.score}｜{v.reason}）"
