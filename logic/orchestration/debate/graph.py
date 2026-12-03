# -*- coding: utf-8 -*-
"""辩论子图的执行顺序：五步线性，没有循环，没有并行。

    advocate ─①─► challenge ─②─► judge ─③─► verify_citations ─► converge
      模型          模型           模型          纯函数            纯函数

为什么是线性而不是"正方反方并行辩"
--------------------------------
反方的输入依赖正方的论点（`target_argument_idx` 要指着某条打）。
并行只能退化成"盲辩"：反方不知道对方说了什么，攻击点容易打偏，
也对应不到论点下标，裁判就画不出"同一点上两种观点"的争议地图。
盲辩作为 v2 的 A/B 实验项保留，v1 不做。

为什么三道闸夹在中间
------------------
见 citations.py：幻觉会沿"正方→反方→裁判"放大，所以要逐手过滤，
而不是最后统一扫一遍。

失败的处理只有一句话：**降级，不抛出**。主图永远能拿到一个可用的出口对象。
"""
from __future__ import annotations

import time

from lca_core.trace import span

from .citations import (has_banned_phrase, verify_adjudication, verify_claim,
                        verify_rebuttal)
from .converge import converge
from .types import (ADVOCATE_FAILED, ADVOCATE_NO_VALID_CLAIM, BUDGET_EXCEEDED,
                    ERROR, FEW_ATTACKS, JUDGE_BANNED_PHRASE, JUDGE_NO_VALID_POINT,
                    DebateInput, DebateResult)
from .trigger import check_trigger


def run_debate(inp: DebateInput, roles, settings) -> DebateResult | None:
    """对外契约：一个 DebateResult，或者 None（跳过/辩不出结果，主图照常走）。"""
    return execute(inp, roles, settings)[0]


def execute(inp: DebateInput, roles, settings) -> tuple[DebateResult | None, str]:
    """同 run_debate，但把"为什么没辩成"一起返回：上层要打标记，测试要断言。"""
    hit_ids = {h.id for h in inp.hits}
    hit_map = {h.id: h.cite for h in inp.hits}
    usage: dict = {}
    started = time.perf_counter()

    trigger = check_trigger(
        enabled=bool(getattr(settings, "debate_enabled", True)),
        task_type=inp.task_type,
        whitelist=getattr(settings, "debate_task_types", ()),
        rag_degraded=bool(inp.budget.get("rag_degraded")),
        hit_count=len(inp.hits),
        min_hits=int(getattr(settings, "debate_min_hits", 2) or 2),
        remaining_budget=inp.remaining_budget,
        min_budget=int(getattr(settings, "debate_min_budget_tokens", 0) or 0))
    if not trigger.ok:
        # 没触发不是一次辩论，只是一次判断：用 event 留下"为什么没进"
        with span("debate", "orchestration", task_type=inp.task_type,
                  hits=len(inp.hits), triggered=False) as sp:
            sp.skip(trigger.reason)
        return None, trigger.reason

    with span("debate", "orchestration", task_type=inp.task_type,
              hits=len(inp.hits), budget_remaining=inp.remaining_budget) as branch:
        try:
            result, reason = _steps(inp, roles, settings, hit_ids, hit_map,
                                    usage, started)
        except Exception as exc:      # noqa: BLE001  辩论不许掀翻主流程
            reason = f"{ERROR}:{type(exc).__name__}"
            result = DebateResult(degraded=True, degrade_reason=reason,
                                  task_type=inp.task_type, hit_map=hit_map,
                                  usage=dict(usage), confidence="低",
                                  elapsed_ms=_ms(started))
        _annotate(branch, result, reason, usage)
        if result is not None:
            result.span_id = branch.span_id or result.span_id
        return result, reason


def _annotate(branch, result: DebateResult | None, reason: str, usage: dict) -> None:
    branch.set(confidence=result.confidence if result else "-",
               points=len(result.adjudication.disputed_points) if result and result.adjudication else 0,
               dropped_attacks=result.dropped_attacks if result else 0,
               tokens=_spent(usage), reason=reason or "-")
    if result is None:
        branch.skip(reason)
    elif result.degraded:
        branch.degrade(reason)


# --------------------------------------------------------------------- 五步
def _steps(inp: DebateInput, roles, settings, hit_ids: set[str], hit_map: dict,
           usage: dict, started: float) -> tuple[DebateResult | None, str]:
    question, hits = inp.question, inp.hits

    # ① 正方 ---------------------------------------------------------
    with span("advocate", "llm", role="advocate", model=_model(roles, "advocate"),
              temperature=settings.debate_advocate_temperature, hits=len(hits)) as sp:
        out = roles.advocate(question, hits, inp.context_summary)
        _add_usage(usage, out.usage)
        sp.set(tokens=_spent(out.usage), retries=out.retries,
               arguments=len(out.value.arguments) if out.ok else 0)
        if not out.ok:
            sp.fail(out.error)
    if not out.ok:
        return None, ADVOCATE_FAILED

    claim, dropped_arguments = verify_claim(out.value, hit_ids)
    if claim is None or claim.empty:
        # 论点全被闸门丢掉：它引用的条目一条都不在检索结果里，这段论证不可用
        return None, ADVOCATE_NO_VALID_CLAIM

    if _left(inp, usage) < 0:
        return _partial(claim, None, None, inp, settings, usage, started, hit_map,
                        dropped_arguments=dropped_arguments,
                        reason=BUDGET_EXCEEDED), BUDGET_EXCEEDED

    # ② 反方（看到的是已洗过的论点，且不含正方自评）---------------------
    with span("challenge", "llm", role="challenge", model=_model(roles, "challenge"),
              temperature=settings.debate_challenger_temperature,
              n_arguments=len(claim.arguments)) as sp:
        out = roles.challenge(question, hits, claim)
        _add_usage(usage, out.usage)
        sp.set(tokens=_spent(out.usage), retries=out.retries,
               attacks=len(out.value.attacks) if out.ok else 0)
        if not out.ok:
            sp.fail(out.error)
    if not out.ok:
        return _partial(claim, None, None, inp, settings, usage, started, hit_map,
                        dropped_arguments=dropped_arguments,
                        reason=FEW_ATTACKS), FEW_ATTACKS

    rebuttal, dropped_attacks = verify_rebuttal(
        out.value, hit_ids, n_arguments=len(claim.arguments))
    if not rebuttal.attacks:
        return _partial(claim, rebuttal, None, inp, settings, usage, started, hit_map,
                        dropped_arguments=dropped_arguments,
                        dropped_attacks=dropped_attacks,
                        reason=FEW_ATTACKS), FEW_ATTACKS

    if _left(inp, usage) < 0:
        return _partial(claim, rebuttal, None, inp, settings, usage, started, hit_map,
                        dropped_arguments=dropped_arguments,
                        dropped_attacks=dropped_attacks,
                        reason=BUDGET_EXCEEDED), BUDGET_EXCEEDED

    # ③ 裁判 ---------------------------------------------------------
    with span("adjudicate", "llm", role="judge", model=_model(roles, "judge"),
              temperature=settings.debate_judge_temperature,
              attacks=len(rebuttal.attacks)) as sp:
        out = roles.judge(question, hits, claim, rebuttal)
        _add_usage(usage, out.usage)
        sp.set(tokens=_spent(out.usage), retries=out.retries,
               points=len(out.value.disputed_points) if out.ok else 0)
        if not out.ok:
            sp.fail(out.error)

    judge_reason = ""
    adjudication = None
    dropped_points = 0
    banned = ""
    if out.ok:
        banned = has_banned_phrase(out.value, settings.debate_banned_phrases)
        if banned:
            # 裁判越界（给概率/判谁对）比没有裁判更糟：整段丢弃，由代码收敛直出
            judge_reason = JUDGE_BANNED_PHRASE
        else:
            adjudication, dropped_points = verify_adjudication(out.value, hit_ids)
            if adjudication is not None and not adjudication.disputed_points:
                adjudication = None
                judge_reason = JUDGE_NO_VALID_POINT
    else:
        judge_reason = JUDGE_NO_VALID_POINT

    # ④ 引用校验（终检与统计）----------------------------------------
    with span("verify_citations", "orchestration") as vsp:
        kept = len(claim.arguments) + len(rebuttal.attacks) + (
            len(adjudication.disputed_points) if adjudication else 0)
        total = (kept + dropped_arguments + dropped_attacks + dropped_points
                 + (len(out.value.disputed_points) if (out.ok and banned) else 0))
        vsp.set(kept=kept, total=total,
                pass_rate=round(kept / total, 3) if total else 0.0,
                dropped_arguments=dropped_arguments, dropped_attacks=dropped_attacks,
                dropped_points=dropped_points,
                banned_phrase=banned or "-", judge_fallback=judge_reason or "-")

    # ⑤ 收敛 ---------------------------------------------------------
    with span("converge", "orchestration") as csp:
        result = converge(
            claim=claim, rebuttal=rebuttal, adjudication=adjudication,
            settings=settings, dropped_attacks=dropped_attacks,
            dropped_arguments=dropped_arguments, dropped_points=dropped_points,
            task_type=inp.task_type, hit_map=hit_map, usage=dict(usage),
            elapsed_ms=_ms(started), judge_failed_reason=judge_reason)
        csp.set(confidence=result.confidence, level="→".join(
            [adjudication.confidence if adjudication else "低", result.confidence]),
            degraded=result.degraded, reason=result.degrade_reason or "-")
    return result, result.degrade_reason


# --------------------------------------------------------------------- 工具
def _partial(claim, rebuttal, adjudication, inp, settings, usage, started, hit_map,
             *, dropped_arguments: int = 0, dropped_attacks: int = 0,
             dropped_points: int = 0, reason: str = "") -> DebateResult:
    """中途失败/超预算：把已经拿到的部分折成降级结果，而不是全丢掉。"""
    result = converge(claim=claim, rebuttal=rebuttal, adjudication=adjudication,
                      settings=settings, dropped_attacks=dropped_attacks,
                      dropped_arguments=dropped_arguments,
                      dropped_points=dropped_points, task_type=inp.task_type,
                      hit_map=hit_map, usage=dict(usage), elapsed_ms=_ms(started))
    result.degraded = True
    if reason:
        result.degrade_reason = reason
    result.confidence = "低"       # 没走完的链路不给中高档，免得看起来像"验过了"
    return result


def _model(roles, role: str) -> str:
    client = getattr(roles, "challenger" if role == "challenge" else "client", None)
    cfg = getattr(client, "cfg", None)
    return str(getattr(cfg, "model", "") or "-")


def _spent(usage: dict) -> int:
    return (int(usage.get("prompt_tokens") or 0)
            + int(usage.get("completion_tokens") or 0))


def _add_usage(total: dict, more: dict) -> None:
    for k, v in (more or {}).items():
        if isinstance(v, int):
            total[k] = int(total.get(k) or 0) + v


def _left(inp: DebateInput, usage: dict) -> int:
    return inp.remaining_budget - _spent(usage)


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
