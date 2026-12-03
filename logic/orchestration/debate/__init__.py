# -*- coding: utf-8 -*-
"""对抗辩论子图（orchestration 的一个条件分支）。

对外只暴露两样东西：
    execute / run_debate   跑一次辩论，拿一个 DebateResult（或 None）
    DebateInput            主图传进来的全部输入

这里**故意不 import roles / graph**：`orchestration.types` 需要用到
`DebateResult`，若包初始化时把 roles（→ lca_core.llm）和提示词一起拉起来，
一个纯数据契约就会牵出一整条模型调用链，反过来让单测更难写。
需要跑辩论的地方显式 `from .debate.graph import execute`。
"""

from .citations import (has_banned_phrase, sanitize_answer_citations,
                        verify_adjudication, verify_claim, verify_rebuttal)
from .converge import compute_confidence, converge, merge_disputed_points
from .trigger import Trigger, check_trigger
from .types import (ATTACK_TYPES, CONFIDENCE_LEVELS, SEVERITIES, Adjudication,
                    Argument, Attack, Claim, DebateInput, DebateResult,
                    DisputedPoint, HitRef, Rebuttal, build_hit_refs)

__all__ = [
    "ATTACK_TYPES", "SEVERITIES", "CONFIDENCE_LEVELS",
    "HitRef", "Argument", "Claim", "Attack", "Rebuttal",
    "DisputedPoint", "Adjudication", "DebateInput", "DebateResult",
    "build_hit_refs", "Trigger", "check_trigger",
    "verify_claim", "verify_rebuttal", "verify_adjudication", "has_banned_phrase",
    "sanitize_answer_citations", "converge", "compute_confidence",
    "merge_disputed_points",
]
