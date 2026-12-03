# -*- coding: utf-8 -*-
"""收敛：把三份产出折成一个 DebateResult。纯函数，零 IO，不 import 任何 LLM。

为什么要用代码算置信度，而不是采信裁判自报
------------------------------------------
裁判也是模型。让它自报"高/中/低"再原样透给用户，等于把"这次分析有多可靠"
交给一个刚刚才读过一堆幻觉候选的模型来打分，它天然偏向乐观（sycophancy）。
所以自报值只当**起点**，再由三条可数的事实往下压：

    · 出现任意"致命"级争议点      → 降一档
    · 丢弃的攻击点超过阈值        → 降一档（说明两边都在编）
    · 正方有效论点少于两条        → 降一档（论据不足，只是话说得顺）

降到"低"就不再降。这样置信度是**可复算的**：同一条 trace 重新跑一遍，
只要事实没变，档位就不变。审计时能解释"为什么是低"。

争议点合并同理：同一件事被三个攻击点指向时，用户看到三条会以为"三处争议"，
实际只有一处。合并按 description 去重、严重度取最高、引用取并集。
"""
from __future__ import annotations

import re

from .types import (ADVOCATE_NO_VALID_CLAIM, CONFIDENCE_LEVELS, FEW_ATTACKS,
                    JUDGE_NO_VALID_POINT, SEVERITY_ORDER, TOO_MANY_DROPPED,
                    Adjudication, Claim, DebateResult, DisputedPoint, Rebuttal)

# 去重前要抹掉的噪声：空白与中英文标点
_NOISE = re.compile(r"[\s，。、；：！？,.;:!?（）()\[\]【】“”‘’\"']+")


def down(level: str, steps: int = 1) -> str:
    """置信度降档。非法档位按"中"处理，不会因为模型写错就报高。"""
    i = CONFIDENCE_LEVELS.index(level) if level in CONFIDENCE_LEVELS else 1
    return CONFIDENCE_LEVELS[min(len(CONFIDENCE_LEVELS) - 1, i + max(0, steps))]


def _key(point: DisputedPoint) -> str:
    """合并键：去掉空白与标点后取前 24 字。

    只按空白归一是不够的——同一个争点被两轮分别写成"劳动关系性质是否成立"和
    "劳动关系性质是否成立！"，用户会看到两条长得一样的焦点，反而更不信。
    """
    return _NOISE.sub("", point.description or "")[:24]


def merge_disputed_points(points: list[DisputedPoint],
                          max_points: int = 5) -> tuple[list[DisputedPoint], int]:
    """同一争议合并、按严重度排序、超上限截断。

    返回 (争议点列表, 被合并掉或截断掉的条数)。截断掉的条数要往上抛：
    用户有权知道"还有几条争议没展开"。
    """
    merged: dict[str, DisputedPoint] = {}
    order: list[str] = []
    for p in points or ():
        k = _key(p) or f"#{len(order)}"
        cur = merged.get(k)
        if cur is None:
            merged[k] = DisputedPoint(
                description=p.description,
                advocate_view=p.advocate_view,
                challenger_view=p.challenger_view,
                cited_hit_ids=list(dict.fromkeys(p.cited_hit_ids or [])),
                severity=p.severity)
            order.append(k)
            continue
        cur.cited_hit_ids = list(dict.fromkeys(cur.cited_hit_ids + list(p.cited_hit_ids or [])))
        if p.advocate_view and p.advocate_view not in cur.advocate_view:
            cur.advocate_view = f"{cur.advocate_view}；{p.advocate_view}".strip("；")
        if p.challenger_view and p.challenger_view not in cur.challenger_view:
            cur.challenger_view = f"{cur.challenger_view}；{p.challenger_view}".strip("；")
        if SEVERITY_ORDER.get(p.severity, 1) < SEVERITY_ORDER.get(cur.severity, 1):
            cur.severity = p.severity

    items = [merged[k] for k in order]
    items.sort(key=lambda p: SEVERITY_ORDER.get(p.severity, 1))
    dropped = max(0, len(items) - int(max_points)) if max_points else 0
    return items[:int(max_points)] if max_points else items, dropped


def compute_confidence(judge_level: str, points: list[DisputedPoint], *,
                       dropped_attacks: int, max_dropped: int,
                       valid_arguments: int) -> str:
    """按三条可数事实从裁判自报档位往下压。"""
    steps = 0
    if any(p.severity == "致命" for p in points or ()):
        steps += 1
    if dropped_attacks > max(0, int(max_dropped)):
        steps += 1
    if valid_arguments < 2:
        steps += 1
    return down(judge_level, steps)


def converge(*, claim: Claim | None, rebuttal: Rebuttal | None,
             adjudication: Adjudication | None, settings,
             dropped_attacks: int = 0, dropped_arguments: int = 0,
             dropped_points: int = 0, task_type: str = "", span_id: str = "",
             hit_map: dict | None = None, usage: dict | None = None,
             elapsed_ms: int = 0, judge_failed_reason: str = "") -> DebateResult:
    """三份产出 → 一个出口对象。降级只记录原因，不抛异常。"""
    max_points = int(getattr(settings, "debate_max_disputed_points", 5) or 5)
    max_dropped = int(getattr(settings, "debate_max_dropped_attacks", 2) or 2)
    min_attacks = int(getattr(settings, "debate_min_attacks", 3) or 3)

    points: list[DisputedPoint] = []
    unresolved: list[str] = []
    overflow = 0
    if adjudication is not None:
        points, overflow = merge_disputed_points(adjudication.disputed_points, max_points)
        adjudication = Adjudication(
            agreed_facts=list(adjudication.agreed_facts or []),
            disputed_points=points,
            confidence=adjudication.confidence,
            unresolved=list(adjudication.unresolved or []))
        if overflow:
            adjudication.unresolved.append(f"另有 {overflow} 条争议点因数量上限未展开")

    # 降级原因按"根本程度"排序：没论据 > 没裁判 > 丢太多 > 攻击点太少
    reason = ""
    valid_args = len(claim.arguments) if claim else 0
    if claim is None or claim.empty:
        reason = ADVOCATE_NO_VALID_CLAIM
    elif adjudication is None:
        reason = judge_failed_reason or JUDGE_NO_VALID_POINT
    elif dropped_attacks > max_dropped:
        reason = TOO_MANY_DROPPED
    elif rebuttal is not None and len(rebuttal.attacks) < min_attacks:
        reason = FEW_ATTACKS

    level = adjudication.confidence if adjudication is not None else "低"
    confidence = compute_confidence(level, points,
                                    dropped_attacks=dropped_attacks,
                                    max_dropped=max_dropped,
                                    valid_arguments=valid_args)

    return DebateResult(
        claim=claim, rebuttal=rebuttal, adjudication=adjudication,
        dropped_attacks=dropped_attacks, dropped_arguments=dropped_arguments,
        dropped_points=dropped_points, degraded=bool(reason), degrade_reason=reason,
        confidence=confidence, task_type=task_type, span_id=span_id,
        hit_map=dict(hit_map or {}), usage=dict(usage or {}),
        elapsed_ms=int(elapsed_ms),
    )
