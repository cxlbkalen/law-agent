# -*- coding: utf-8 -*-
"""触发判定：这一轮到底该不该开辩论。

抽成独立纯函数是为了能穷举——四个条件任意一个不满足就不该进，
而"该不该进"错了的代价是双向的：漏进会丢质量，错进会白烧三倍 token。
放一个纯函数里，测试就能把 2×3×3×2 的组合全打一遍。

判定顺序有意为之：先看开关与类型（便宜、确定），再看检索状态（决定有没有据可辩），
最后看预算（最贵、最动态）。这样降级原因永远是**最根本的那一个**。
"""
from __future__ import annotations

from dataclasses import dataclass

from .types import (SKIP_BUDGET, SKIP_DISABLED, SKIP_FEW_HITS, SKIP_LATENCY,
                    SKIP_RAG_DEGRADED, SKIP_TASK_TYPE)


@dataclass
class Trigger:
    ok: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok


def check_trigger(*, enabled: bool = True, task_type: str = "",
                  whitelist=None, rag_degraded: bool = False,
                  hit_count: int = 0, min_hits: int = 2,
                  remaining_budget: int = 10 ** 9,
                  min_budget: int = 6000,
                  remaining_ms: int = 10 ** 9,
                  min_ms: int = 0) -> Trigger:
    """五个条件全部满足才进辩论。

    · 任务类型在白名单：不是所有法律问题都值得互辩（"怎么写起诉状"辩不出东西）；
    · 检索状态正常：降级/为空时两边都没有共享的事实基础，互辩会把幻觉乘二；
    · 命中数够：一条条文撑不起"正方有据、反方能攻"；
    · 预算够：三个 Agent 三次调用，预算见底时宁可不出这一版；
    · 时间够：token 预算管钱，这条管用户等多久——三个模型串行跑不完的活，
      开了也只是让用户多等 20 秒再拿到一份没辩完的答复。
    """
    if not enabled:
        return Trigger(False, SKIP_DISABLED)

    allowed = tuple(whitelist or ())
    if not task_type or (allowed and task_type not in allowed):
        return Trigger(False, SKIP_TASK_TYPE)

    if rag_degraded:
        # 最危险的一种"勉强进入"：两边都引不出条文，却都言之凿凿
        return Trigger(False, SKIP_RAG_DEGRADED)

    if int(hit_count) < max(1, int(min_hits)):
        return Trigger(False, SKIP_FEW_HITS)

    if int(min_budget) > 0 and int(remaining_budget) < int(min_budget):
        return Trigger(False, SKIP_BUDGET)

    if int(min_ms) > 0 and int(remaining_ms) < int(min_ms):
        return Trigger(False, SKIP_LATENCY)

    return Trigger(True, "")
