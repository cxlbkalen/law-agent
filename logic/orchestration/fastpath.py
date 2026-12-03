# -*- coding: utf-8 -*-
"""入口快速路径：寒暄与"你能做什么"这类问题，不该走完整的规划链。

为什么值得单独做
-----------------
一次法律咨询的 LLM 调用链大致是：输入层 judge（若触发）→ 摘要（若触发）→
planner → 逐任务执行 → verify → synthesize，至少 3–5 次**串行**调用，
每条都要等模型首 token。C 端对首字延迟极敏感，而"你好""在吗""你是谁"
这类消息根本不需要检索、不需要拆任务、不需要引用校验。

关于"planner 与 verify 能不能合并"
----------------------------------
**结构上不能**：planner 在执行前跑，verify 在执行后跑，中间隔着工具与模型调用。
合并成一次调用，等于让模型在还没看到执行结果时就判断"任务是否完成"。
能做的是另外两条：
    ① 这类寒暄问题在入口就短路（本文件）；
    ② 对真正走完整链的问题，verify 允许用规则模式（`LCA_VERIFY_MODE=rules`），
       省掉一次模型调用，代价是判断更粗——见 planner.verify_rules。

宁可保守：只要文本里出现任何法律线索词，就不走快速路径。把"我合同有问题"
误判成寒暄，比多花 3 秒严重得多。
"""
from __future__ import annotations

import re

__all__ = ["detect_fast", "detect_solo", "FAST_GREETING", "FAST_CLARIFY"]

FAST_GREETING = "greeting"
FAST_CLARIFY = "clarify"

# 出现这些词就说明用户可能真的有法律问题，绝不能短路
_LEGAL_HINTS = (
    "合同", "劳动", "仲裁", "离职", "辞退", "工资", "欠薪", "赔偿", "补偿",
    "离婚", "结婚", "抚养", "继承", "遗嘱", "起诉", "法院", "律师", "法条",
    "法律", "规定", "条例", "工伤", "社保", "定金", "违约", "侵权", "债务",
    "借款", "欠钱", "诈骗", "刑事", "行政", "证据", "诉讼", "开庭", "执行",
    "房", "车", "公司", "员工", "雇主", "案", "判", "罪", "时效", "维权")

_GREETINGS = ("你好", "您好", "哈喽", "hi", "hello", "在吗", "在么",
              "谢谢", "感谢", "早上好", "中午好", "晚上好", "再见", "拜拜")
_CLARIFY = ("你是谁", "你叫什么", "你能做什么", "你能帮我什么", "能帮我什么",
            "有什么功能", "你会什么", "怎么用", "使用方法", "什么意思")


def detect_fast(text: str) -> str:
    """返回 `greeting` / `clarify`；空串表示必须走完整链路。"""
    s = re.sub(r"\s+", "", str(text or "")).lower()
    if not s or len(s) > 30:
        return ""
    if any(k in s for k in _LEGAL_HINTS):
        return ""
    plain = s.strip("。！？!?,，.~～")
    for g in _GREETINGS:
        if plain == g or (len(g) >= 2 and g in plain and len(plain) <= len(g) + 4):
            return FAST_GREETING
    if any(k in s for k in _CLARIFY):
        return FAST_CLARIFY
    return ""


# --------------------------------------------------------------- 单场景直答
# 一个"自行车追尾电动车怎么办"被拆成 4 个子任务 → 1 次规划 + 4 次子任务生成
# + 1 次汇总，共 6 次模型调用、62 秒，只为了答一个争议场景。子任务写一遍、
# 汇总再重写一遍，纯属把同一段分析买两次。
#
# 这条路径的前提是：**问题里只有一个争议场景**。拆任务的价值来自"多个独立的
# 子问题可以各查各的法条"，一旦只有一个场景，拆任务就只剩开销。
#
# 判定必须保守——误判的代价是"多问的一个问题被漏答"，比多花 40 秒严重得多。
# 所以只要出现并列、比较、多问号、法律罗列任何一种，就交给完整规划链。
_MULTI_MARKERS = (
    "分别", "以及", "同时", "另外", "还有", "并且", "各自", "依次",
    "第一", "第二", "第三", "其一", "其二", "①", "②", "③",
    "；", ";", "、", "\n", "两个问题", "几个问题",
)
_COMPARE_MARKERS = (
    "比较", "区别", "差异", "不同", "优先", "冲突", "哪个", "哪种",
    "对比", "vs", "VS", "效力层级", "适用哪",
)
_TEMPORAL_MARKERS = (
    "当时", "那年", "当年", "以前", "此前", "旧法", "老法", "已废止",
    "废止前", "法不溯及", "现行", "现在",
)
_REFERENCE_MARKERS = (
    "这两个", "这两部", "这俩", "上述", "前者", "后者", "二者", "它们",
)
# "能不能赢"这类要评断的问题，价值恰恰在对抗辩论（三个角色互相拆一遍）。
# 单场景直答没有规划环节，也就没有 task_type，辩论永远不会触发——
# 所以这类问题必须留给完整链，不能图快。
_JUDGE_MARKERS = (
    "胜诉", "打赢", "能赢", "胜算", "赢面", "赔多少", "风险有多大", "有多大把握",
)
# 出现"法名 + 条号"的交给强实体旁路（graph 里先判），这里只做兜底不出错
_ARTICLE_RE = re.compile(r"第?[一二三四五六七八九十百千零〇两0-9]{1,6}条")


def detect_solo(text: str, *, max_chars: int = 80) -> bool:
    """单场景直答判定。True 表示「一次检索 + 一次生成」就够，不必拆任务。

    返回 True 的必要条件（全部满足）：
        · 是一句真正的法律问题（含法律线索词）；
        · 长度不超过 `max_chars`（再长通常夹带了多个事实或子问）；
        · 没有并列/比较/时间/指代标记；
        · 最多一个问号，且不含"法名+条号"。
    """
    s = re.sub(r"\s+", "", str(text or ""))
    if not s or len(s) > max_chars:
        return False
    if not any(k in s for k in _LEGAL_HINTS):
        return False
    for group in (_MULTI_MARKERS, _COMPARE_MARKERS, _TEMPORAL_MARKERS,
                  _REFERENCE_MARKERS, _JUDGE_MARKERS):
        if any(k in s for k in group):
            return False
    if s.count("？") + s.count("?") > 1:
        return False
    if _ARTICLE_RE.search(s):
        return False
    return True
