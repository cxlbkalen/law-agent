# -*- coding: utf-8 -*-
"""plan-and-execute 的节点实现。每个节点只做一件事，只返回自己改动的字段。

     intake ──(被拦)──► reject ─► END
        └─► plan ─► dispatch ──(有可跑任务)──► execute ─┐
                        │                              │
                        └─(队列空)─► verify ◄──────────┘
                                       │
                        all_done 或 rounds≥3 ─► finalize ─► END
                                       └─(还有没做完的)─► revise ─► dispatch

两条不变量，改代码时别破坏：
  1. **一轮用户提问只写一条记忆**。子任务执行 `remember=False`，
     否则滚动摘要会把一轮对话拆成七八条，五轮窗口瞬间失效。
  2. **dispatch 必须能收敛**。任何 pending 任务要么有可跑的路，要么被标 skipped，
     否则 execute↔dispatch 会死循环。所以校验轮数上限之外还有一层"依赖不可满足→跳过"。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from typing import TypedDict

from agent_context import AgentContextLayer, TurnInput
from agent_context.context import resolve_reference
from lca_core.config import Settings, get_settings
from lca_core.trace import event, span, use_trace
from retrieval import Retriever, build_retriever, render_hits
from retrieval.exact import parse_strong_article
from retrieval.query_enhance import enhance
from user_input import EntryLayer, IngressRequest

from .consult_mode import (MODE_CASE, MODE_KNOWLEDGE, detect_consult_mode,
                           mode_brief)
from .debate import build_hit_refs, check_trigger, sanitize_answer_citations
from .debate.graph import execute as run_debate
from .debate.roles import Roles
from .debate.types import DebateInput, DebateResult, is_skip_reason
from .fastpath import FAST_CLARIFY, detect_fast
from .planner import Planner, dump_plan
from .prompts import Prompts
from .protocols import ContextLike, EntryLike, LLMLike, RetrieverLike
from .types import (STATUS_DONE, STATUS_FAILED, STATUS_PENDING, STATUS_SKIPPED,
                    TASK_TYPE_GENERAL, FlowOutput, FlowStats, Task, TaskResult,
                    VerifyReport)

MAX_MERGED_HITS = 6           # Top5 足够；第 6 条容错，超过就是给模型灌噪音


# --------------------------------------------------------------------- 依赖
@dataclass
class Deps:
    """跑这一轮需要的全部下游。类型写成 Protocol 而不是具体类：

    编排层其实只需要 `search/merge`、`run(turn)` 这几招，写具体类会让人以为
    它可以随手调下游的私有方法，也让测试必须造整个真对象。契约见 protocols.py。
    """

    settings: Settings
    client: LLMLike | None = None
    entry: EntryLike | None = None
    context: ContextLike | None = None
    retriever: RetrieverLike | None = None
    planner: Planner | None = None
    prompts: Prompts | None = None
    roles: Roles | None = None
    max_rounds: int = 3
    max_tasks: int = 5

    def ensure(self) -> "Deps":
        self.prompts = self.prompts or Prompts()
        self.context = self.context or AgentContextLayer(settings=self.settings,
                                                         client=self.client)
        self.retriever = self.retriever or build_retriever()
        self.planner = self.planner or Planner(self.client, prompts=self.prompts,
                                               max_tasks=self.max_tasks,
                                               max_rounds=self.max_rounds)
        if self.roles is None and self.client is not None:
            # 三个辩手共用同一个客户端；要做跨模型对照时把 challenger_client 传进来
            self.roles = Roles(self.client, self.prompts, self.settings,
                               challenger_client=None)
        return self


def build_deps(settings: Settings | None = None, *, client=None, entry=None,
               context=None, retriever=None, planner=None,
               max_rounds: int | None = None, max_tasks: int | None = None) -> Deps:
    import os
    s = settings or get_settings()
    if client is None and s.chat.usable:
        try:
            from lca_core.llm import ChatClient
            client = ChatClient(s.chat)
        except Exception:      # noqa: BLE001  离线/无 Key 时降级运行
            client = None
    if entry is None:
        try:
            entry = EntryLayer(settings=s, client=client)
        except Exception:      # noqa: BLE001
            entry = None
    return Deps(
        settings=s, client=client, entry=entry, context=context,
        retriever=retriever, planner=planner,
        max_rounds=int(max_rounds or os.environ.get("LCA_PLAN_MAX_ROUNDS") or 3),
        max_tasks=int(max_tasks or os.environ.get("LCA_PLAN_MAX_TASKS") or 5),
    ).ensure()


# --------------------------------------------------------------------- 状态
class AgentState(TypedDict, total=False):
    """图的状态。分四组：输入 / 输入层产物 / 计划与执行 / 校验与出口。"""

    # —— 输入
    request: str
    session_id: str
    turn_id: str
    trace_id: str                       # 全链路追踪号，节点据此重新绑定 trace
    stream_sink: object                 # 最终答复流式回调；只传给 synthesize
    t0: float
    # —— 输入层产物
    packet: object                      # EntryPacket
    question: str
    blocked: bool
    consult_mode: str                   # knowledge（问规则）/ case（讲自己的事）
    # —— 计划
    plan: list                          # list[Task]
    task_type: str                      # 本轮最"需要评断"的任务类型（决定是否辩论）
    temporal: dict                      # 时间路由：current / historical
    reference: dict                     # 上下文指代解析：这两个法典 → 宪法/合同法
    # —— 执行
    current: str                        # 当前任务 id，dispatch 决定
    batch: list                         # 本批要一起跑的任务 id（并发；空则退回 current）
    results: list                       # list[TaskResult]
    rag_results: list                   # list[RetrievalResult]
    budget: dict                        # {limit, used, remaining}
    # —— 校验
    rounds: int
    verify: VerifyReport
    # —— 对抗辩论（条件分支）
    debate: DebateResult | None
    debate_ran: bool
    # —— 出口
    answer: str
    strong_fallback: bool               # 强实体旁路失败，回退完整链
    solo_fallback: bool                 # 单场景直答失败，回退完整链
    stats: FlowStats
    flags: list
    errors: list
    trace: list
    output: FlowOutput


def reset_state(request: str, session_id: str = "default",
                turn_id: str = "", trace_id: str = "",
                token_budget: int = 0, rag_calls_base: int = 0,
                stream_sink=None) -> AgentState:
    return {"request": request or "", "session_id": session_id or "default",
            "turn_id": turn_id or "", "trace_id": trace_id or "",
            "stream_sink": stream_sink,
            "t0": time.perf_counter(),
            # 检索引擎累计调用数的本轮基线：预取与执行都打引擎，
            # 只有差值才是"这一轮真花了几次检索"
            "rag_calls_base": int(rag_calls_base or 0),
            "blocked": False, "results": [], "rag_results": [], "rounds": 0,
            "batch": [], "task_type": TASK_TYPE_GENERAL, "debate": None, "debate_ran": False,
            "budget": {"limit": int(token_budget or 0), "used": 0},
            "flags": [], "errors": [], "trace": []}


def _budget_used(state: AgentState) -> int:
    return int((state.get("budget") or {}).get("used") or 0)


def _remaining_budget(state: AgentState) -> int:
    b = state.get("budget") or {}
    limit = int(b.get("limit") or 0)
    return max(0, limit - int(b.get("used") or 0)) if limit else 10 ** 9


def _elapsed_ms(state: AgentState) -> int:
    return int((time.perf_counter() - float(state.get("t0") or time.perf_counter())) * 1000)


def _remaining_ms(state: AgentState, settings) -> int:
    """剩余延迟预算。0 或未配置 → 不限（返回一个很大的数）。"""
    limit = int(getattr(settings, "latency_budget_ms", 0) or 0)
    if limit <= 0:
        return 10 ** 9
    return max(0, limit - _elapsed_ms(state))


def _looks_truncated(usage: dict, limit: int) -> bool:
    """completion 顶到 max_tokens 了：基本可以断定是被截断。

    留 8 个 token 余量——"恰好写满又自然收尾"的概率低到可以忽略，
    而漏判一次就意味着交出一份断在半句话的法律意见。
    """
    if limit <= 0:
        return False
    done = int((usage or {}).get("completion_tokens") or 0)
    return done >= limit - 8


def _track_usage(state: AgentState, usage: dict) -> dict:
    """把一次模型调用的 token 累进预算。没有 usage（假模型/离线）就原样返回。"""
    b = dict(state.get("budget") or {"limit": 0, "used": 0})
    add = 0
    for k in ("prompt_tokens", "completion_tokens"):
        v = (usage or {}).get(k)
        if isinstance(v, int):
            add += v
    b["used"] = int(b.get("used") or 0) + add
    return b


# --------------------------------------------------------------------- 节点
def _resolve_reference(deps: Deps, question: str, session_id: str) -> dict | None:
    try:
        history = deps.context.history(session_id) if deps.context else []
    except Exception:      # noqa: BLE001  指代解析失败不能阻断问答
        history = []
    return resolve_reference(question, history)


def node_intake(state: AgentState, deps: Deps) -> dict:
    """入口：先过用户输入层（归一化 + 内容安全 + 去重），再决定是拒答还是规划。"""
    trace = list(state.get("trace") or [])
    req = state.get("request") or ""
    if deps.entry is None:
        trace.append("未接入用户输入层，原文直接进入规划")
        event("intake_skipped", "user_input", reason="未接入输入层")
        mode = detect_consult_mode(req)
        trace.append(mode_brief(mode))
        return {"question": req.strip(), "packet": None, "trace": trace,
                "consult_mode": mode.mode, "flags": [f"consult:{mode.mode}"],
                "reference": _resolve_reference(deps, req.strip(),
                                                state.get("session_id") or "default")}

    with span("intake", "user_input",
              session=state.get("session_id") or "default") as sp:
        packet = deps.entry.run(IngressRequest(text=req,
                                              session_id=state.get("session_id") or "default",
                                              turn_id=state.get("turn_id") or ""))
        sp.set(mode=getattr(packet, "content_mode", "") or "",
               chars=len(packet.text or ""),
               blocked=bool(packet.blocked),
               off_topic=bool(getattr(packet, "off_topic", False)),
               dedup=(getattr(packet, "dedup", None) or {}).get("status") or "-")
        if packet.blocked:
            sp.skip("输入层拒答")
    question = (packet.text or packet.display_text or req).strip()
    trace.append(f"输入层：{packet.brief()}")

    # 咨询类型：问规则（科普）还是在讲自己的事（案件）。纯规则，零模型调用。
    mode = detect_consult_mode(question if not packet.blocked else req)
    trace.append(mode_brief(mode))
    out: dict = {"packet": packet, "question": question, "trace": trace,
                 "consult_mode": mode.mode, "flags": [f"consult:{mode.mode}"]}
    ref = _resolve_reference(deps, question, state.get("session_id") or "default")
    if ref:
        out["reference"] = ref
        out["flags"] = list(out.get("flags") or []) + [
            f"reference_resolved:{ref['phrase']}"]
        trace.append("指代解析：" + ref["block"].replace("\n", " ").strip())
    if packet.blocked:
        # 两种拒答在这里分开：话术不同，审计口径也不同（违规 vs 领域不符）
        if getattr(packet, "off_topic", False):
            guard = dict(getattr(packet, "guard", None) or {})
            category = str(guard.get("category") or "").strip()
            reply = packet.refusal or "这个问题不在我的服务范围内。"
            out["flags"] = list(out.get("flags") or []) + [
                "off_topic" + (f":{category}" if category else "")]
            trace.append(f"与法律无关（{category or '未分类'}），输入层直接拒答，"
                         f"未进入规划")
        else:
            reply = packet.refusal or "这个请求我不能处理。"
            trace.append("被内容安全拦截，直接结束")
        out["blocked"] = True
        out["answer"] = reply
    return out


def node_plan(state: AgentState, deps: Deps) -> dict:
    """让模型把问题拆成子任务。规划失败退化为单任务，绝不空跑。"""
    trace = list(state.get("trace") or [])
    flags = list(state.get("flags") or [])
    question = state.get("question") or ""
    reference = dict(state.get("reference") or {})
    plan_question = _resolved_question(question, reference)
    mode = state.get("consult_mode") or MODE_KNOWLEDGE

    with span("plan", "orchestration", question=question,
              max_tasks=deps.max_tasks, consult=mode) as sp:
        tasks, plan_flags = deps.planner.plan(plan_question, case_hint=_case_hint(state),
                                              mode=mode)
        task_type = _pick_task_type(tasks, deps.settings.debate_task_types)
        sp.set(tasks=len(tasks), rag_tasks=sum(1 for t in tasks if t.needs_rag),
               flags=len(plan_flags), task_type=task_type)
        if plan_flags:
            sp.set(plan_flags=list(plan_flags))
        if not tasks:
            sp.degrade("规划为空，已退化为单任务兜底")
    flags.extend(plan_flags)
    qp = enhance(plan_question, region_hint=question)
    temporal = {"time_scope": qp.time_scope, "year": qp.year,
                "temporal_note": qp.temporal_note,
                "allow_superseded": qp.allow_superseded}
    if qp.time_scope == "historical":
        flags.append(f"temporal_route:{qp.year or 'marker'}")
        trace.append(qp.temporal_note or "识别历史时点，检索放行已废止法")
    trace.append(f"规划出 {len(tasks)} 个子任务：")
    trace.append(dump_plan(tasks))
    if task_type != TASK_TYPE_GENERAL:
        trace.append(f"本轮涉及「{task_type}」，满足条件时将进入对抗辩论")
    for t in tasks:
        if t.needs_rag and not (t.query or "").strip():
            flags.append(f"task_no_query:{t.id}")
    trace.extend(_prefetch(tasks, deps, question))
    return {"plan": tasks, "task_type": task_type, "temporal": temporal,
            "reference": reference, "flags": flags, "trace": trace}


def _prefetch(tasks: list[Task], deps: Deps, question: str = "") -> list[str]:
    """规划完就把要检索的查询一次跑掉（能并发就并发），后面逐个任务执行时直接命中缓存。

    为什么放在规划之后：检索词是计划给的，计划没出来之前无从预取；
    而计划一出来，所有检索词都是已知的，跟执行顺序无关。这一步把"检索等待"
    从串行链路里挪了出来——3 个任务各 200ms，串行 600ms，并发 200ms。

    为什么执行仍然串行：子任务之间有 `depends_on`，而且都要写同一份上下文；
    真并行执行会让上下文互相污染、token 预算算不准、trace 也交错成一团。
    并发的收益在这里是"省等待"，不是"省算力"。
    """
    if not getattr(deps.settings, "prefetch_rag", True):
        return []
    if deps.retriever is None:
        return []
    pairs = [(t.query or t.goal, True) for t in tasks if t.needs_rag]
    pairs = [(q, True) for q, _ in pairs if (q or "").strip()]
    if len(pairs) < 2:
        return []          # 只有一个查询时并发没有意义，还会多一层线程开销

    parallel = bool(getattr(deps.retriever, "concurrent", False))
    try:
        with span("prefetch", "retrieval", queries=len(pairs), parallel=parallel) as sp:
            results = deps.retriever.search_many(pairs, parallel=parallel,
                                                  region_hint=question)
            hits = sum(len(r.hits) for r in results)
            bad = [r for r in results if getattr(r, "degraded", False)]
            sp.set(hits=hits, degraded=len(bad))
            if bad:
                sp.degrade(bad[0].reason or "检索降级")
        return [f"预取检索 {len(pairs)} 条查询：命中 {hits} 条"
                + ("（并发）" if parallel else "（串行，引擎不支持并发）")]
    except Exception as exc:      # noqa: BLE001  预取失败不影响主流程，执行时会重检
        return [f"预取检索失败，改由执行阶段检索：{type(exc).__name__}"]


def node_dispatch(state: AgentState, deps: Deps) -> dict:
    """挑一批能并发的任务。依赖已失败/跳过的任务就地标 skipped，防止死等。

    为什么改成"一批"：一次只派一个任务，4 个任务就是 4 段串行的 15 秒。
    互不依赖的任务之间没有任何理由排队——它们读同一份上下文快照、
    写各自的结果槽位，合并时按派发顺序回来就行。

    同一批里不可能有相互依赖：能进批的前提是依赖**已经是 DONE**，
    而此刻能选的都是 PENDING，两个 PENDING 任务不可能互相依赖。
    """
    tasks: list[Task] = list(state.get("plan") or [])
    trace = list(state.get("trace") or [])
    status = {t.id: t.status for t in tasks}
    out: list[Task] = []
    batch: list[str] = []
    limit = max(1, int(getattr(deps.settings, "task_parallel", 1) or 1))

    for t in tasks:
        if t.status != STATUS_PENDING:
            out.append(t)
            continue
        dep_bad = [d for d in t.depends_on
                   if status.get(d) in (STATUS_FAILED, STATUS_SKIPPED)]
        dep_wait = [d for d in t.depends_on if status.get(d) == STATUS_PENDING]
        if dep_bad:
            out.append(replace(t, status=STATUS_SKIPPED,
                               hint=f"依赖任务 {','.join(dep_bad)} 未完成"))
            trace.append(f"跳过 {t.id}（依赖 {','.join(dep_bad)} 未完成）")
            status[t.id] = STATUS_SKIPPED
            continue
        if dep_wait:
            out.append(t)          # 先跑它的前置任务，这轮不选它
            continue
        if len(batch) < limit:
            batch.append(t.id)
        out.append(t)

    out_map = {t.id: t for t in out}
    remaining = [t.id for t in out if t.status == STATUS_PENDING]
    skipped = [t.id for t in out if t.status == STATUS_SKIPPED]
    event("dispatch", "orchestration", picked=",".join(batch) or "-",
          size=len(batch),
          pending=len(remaining), skipped=len(skipped),
          waiting=",".join(remaining) if remaining else "-")
    for tid in batch:
        p = out_map[tid]
        trace.append(f"派发 {tid}：{p.goal}"
                     + ("（需检索）" if p.needs_rag else "（不检索）"))
    if not batch:
        trace.append("没有可执行任务" + (f"，仍在等待：{','.join(remaining)}" if remaining else ""))
    return {"plan": out, "current": batch[0] if batch else "",
            "batch": batch, "trace": trace}


# 检索串行闸：引擎（Chroma + BGE）不是线程安全的，所以并发只发生在**模型调用**上。
# 批内每个线程都要进闸取一次检索结果，通常命中规划阶段的预取缓存（0 ms）；
# 真正冷启动的那一次由第一个进闸的线程付出，其余线程等它——反正它们本来就要等模型。
_SEARCH_LOCK = threading.Lock()


def _execute_one(task: Task, *, question: str, session_id: str, turn_id: str,
                 rounds: int, dep_results: list, deps: Deps,
                 temporal: dict | None = None,
                 reference: dict | None = None) -> dict:
    """跑一个任务：检索 → 调模型。**不读写 state**，只返回结果。

    切成纯函数是为了并发时只有一个可共享的东西：只读快照。
    任何对 state 的写入都必须回到主线程按派发顺序做，否则计数会丢、顺序会乱。
    """
    flags: list[str] = []
    errors: list[str] = []
    lines: list[str] = []
    usage: dict = {}
    rag = None

    with span("task", "orchestration", task=task.id, needs_rag=task.needs_rag,
              attempt=task.attempts + 1, batch=True) as sp:
        # 1) 检索：闸内串行
        with _SEARCH_LOCK:
            rag = deps.retriever.search(task.query or task.goal, need=task.needs_rag,
                                        region_hint=question)
        if rag.degraded:
            flags.append("rag_degraded")
            lines.append(f"{task.id} 检索不可用：{rag.reason}")
        elif rag.skipped:
            lines.append(f"{task.id} 跳过检索")
        else:
            lines.append(f"{task.id} 检索「{rag.query}」→ {rag.brief()}"
                         + ("（缓存）" if rag.cached else ""))

        # 2) 调模型完成这一个任务
        result = TaskResult(task_id=task.id, round=rounds,
                            rag_query=rag.query if not rag.skipped else "",
                            rag_hits=len(rag.hits), rag_degraded=rag.degraded,
                            rag_skipped=rag.skipped)
        t0 = time.perf_counter()
        try:
            out = deps.context.run(
                TurnInput(question=_task_question(task, question, dep_results,
                                                  temporal=temporal,
                                                  reference=reference),
                          rag_text=_rag_text_for(rag),
                          session_id=session_id,
                          turn_id=f"{turn_id}.{task.id}" if turn_id else f"sub_{task.id}",
                          meta={"source": "task", "task_id": task.id,
                                # 子任务只产出要点，不该按最终答复的 6144 给预算：
                                # 那会让每次子任务都可能写满一篇长文（实测 4 个子任务
                                # 的 token 占了整轮 27.5k 的一大半）。
                                "max_tokens": int(getattr(
                                    deps.settings, "task_max_tokens", 0) or 0)}),
                remember=False, use_history=False)
            usage = dict(getattr(out, "usage", None) or {})
            result.answer = out.answer or ""
            result.ok = bool(result.answer)
            if not result.ok:
                result.error = "；".join(out.raw.get("errors") or []) or "模型未返回内容"
                flags.extend(out.flags[:3])
        except Exception as exc:      # noqa: BLE001  单任务失败不能掀翻整轮
            result.error = f"{type(exc).__name__}: {exc}"
            errors.append(f"{task.id} 执行失败：{result.error}")
        result.elapsed_ms = int((time.perf_counter() - t0) * 1000)

        sp.set(ok=result.ok, hits=len(rag.hits), rag_skipped=rag.skipped,
               answer_chars=len(result.answer), llm_ms=result.elapsed_ms,
               tokens=int(usage.get("prompt_tokens") or 0)
               + int(usage.get("completion_tokens") or 0))
        if not result.ok:
            sp.fail(result.error or "未产出内容")
    return {"task": task, "result": result, "rag": rag, "usage": usage,
            "flags": flags, "errors": errors, "trace": lines}


def node_execute(state: AgentState, deps: Deps) -> dict:
    """执行一批任务：批内并发，合并顺序固定为派发顺序。

    并发只叠"等模型"的时间，不叠算力也不叠检索。批内任务看到的上下文快照
    是**批开始前**的——同批任务互不依赖，本就不该看见彼此的结论。
    """
    tasks: list[Task] = list(state.get("plan") or [])
    by_id = {t.id: t for t in tasks}
    results: list[TaskResult] = list(state.get("results") or [])
    rag_results: list = list(state.get("rag_results") or [])
    flags = list(state.get("flags") or [])
    errors = list(state.get("errors") or [])
    trace = list(state.get("trace") or [])
    budget = dict(state.get("budget") or {"limit": 0, "used": 0})

    ids = [i for i in (state.get("batch") or []) if i in by_id]
    if not ids:                                   # 兼容只设了 current 的旧状态
        cid = state.get("current") or ""
        ids = [cid] if cid in by_id else []
    if not ids:
        return {"current": "", "batch": [], "trace": trace}

    rounds = int(state.get("rounds") or 0) + 1
    question = state.get("question") or ""
    session_id = state.get("session_id") or "default"
    turn_id = state.get("turn_id") or ""
    trace_id = state.get("trace_id") or ""
    temporal = dict(state.get("temporal") or {})
    reference = dict(state.get("reference") or {})
    snapshot = list(results)          # 批开始前的结论：同批任务互相看不见

    def job(tid: str) -> dict:
        task = by_id[tid]
        dep_results = [r for r in snapshot if r.task_id in task.depends_on]
        # 工作线程默认拿不到 trace 上下文（ContextVar 不跨线程），要按 id 重新绑定，
        # 否则并发任务的模型调用会静默地不记 span——数据看起来正常，其实全丢了。
        with use_trace(trace_id):
            try:
                return _execute_one(task, question=question, session_id=session_id,
                                    turn_id=turn_id, rounds=rounds,
                                    dep_results=dep_results, deps=deps,
                                    temporal=temporal,
                                    reference=reference)
            except Exception as exc:      # noqa: BLE001  线程里抛异常会带走整批
                res = TaskResult(task_id=tid, round=rounds,
                                 error=f"{type(exc).__name__}: {exc}")
                return {"task": task, "result": res, "rag": None, "usage": {},
                        "flags": [], "errors": [f"{tid} 执行失败：{res.error}"],
                        "trace": []}

    workers = min(len(ids), max(1, int(getattr(deps.settings, "task_parallel", 1) or 1)))
    if len(ids) == 1 or workers == 1:
        outcomes = [job(i) for i in ids]
    else:
        event("batch", "orchestration", size=len(ids), workers=workers,
              tasks=",".join(ids))
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="lca-task") as pool:
            # 每条任务带一份上下文副本进去：ContextVar 不跨线程，不继承就会
            # 静默丢 trace（看着没报错，span 全没了），也会丢父 span 的嵌套关系。
            # 每个 ctx 只进一次，互不干扰。
            futures = [pool.submit(copy_context().run, job, i) for i in ids]
            # 按提交顺序取结果：合并顺序 = 派发顺序，与谁先跑完无关
            outcomes = [f.result() for f in futures]

    new_plan = list(tasks)
    for oc in outcomes:
        task: Task = oc["task"]
        result: TaskResult = oc["result"]
        results.append(result)
        if oc.get("rag") is not None:
            rag_results.append(oc["rag"])
        flags.extend(oc.get("flags") or [])
        errors.extend(oc.get("errors") or [])
        trace.extend(oc.get("trace") or [])
        # token 必须回到主线程顺序累加：budget 是共享计数，并发写会丢
        budget = _track_usage({"budget": budget}, oc.get("usage") or {})
        new_plan = [replace(t, status=STATUS_DONE if result.ok else STATUS_FAILED,
                            attempts=t.attempts + 1, hint="")
                    if t.id == task.id else t for t in new_plan]
        trace.append(f"{task.id} {'完成' if result.ok else '失败'}"
                     f"（{len(result.answer)} 字，{result.elapsed_ms}ms）"
                     + (f"｜{result.error}" if result.error else ""))

    return {"plan": new_plan, "results": results, "rag_results": rag_results,
            "budget": budget, "flags": flags, "errors": errors, "trace": trace,
            "batch": []}


def node_verify(state: AgentState, deps: Deps) -> dict:
    """校验子任务是否真的完成。每校验一次算一轮，轮数就是重试预算。"""
    tasks: list[Task] = list(state.get("plan") or [])
    results: list[TaskResult] = list(state.get("results") or [])
    flags = list(state.get("flags") or [])
    trace = list(state.get("trace") or [])
    rounds = int(state.get("rounds") or 0) + 1

    with span("verify", "orchestration", round=rounds, tasks=len(tasks)) as sp:
        mode = str(getattr(deps.settings, "verify_mode", "auto") or "auto")
        sp.set(mode=mode)
        if mode == "model":
            report = deps.planner.verify(state.get("question") or "", tasks, results)
        else:
            # 规则先判。它保守：拿不准时判未完成，宁可触发重试也不放空话过去。
            report = deps.planner.verify_rules(tasks, results)
            stuck_pre = _unrecoverable(tasks, results, set(report.missing))
            retryable = [m for m in report.missing if m not in stuck_pre]
            if mode == "auto" and not report.all_done and retryable:
                # 规则说"有未完成"才请模型复核——因为规则看不出"答了一堆但答非所问"，
                # 这类误判会让好答案被无谓重试。
                # 反过来，规则说"全完成"时不再问模型：它是保守的，说完成就是真完成，
                # 再问一次只是把同一个判断重新买一遍（实测 12–44 s）。
                #
                # 也不复核"注定修不好的项"：检索引擎不可用时，模型复核只会得出
                # "确实没依据"——这是规则已经知道的事，花 15–20 s 买一个已知答案没有意义。
                sp.set(rules_missing=",".join(report.missing) or "-", escalated=True)
                second = deps.planner.verify(state.get("question") or "", tasks, results)
                if second.degraded:
                    # 复核器挂了就退回规则结论，不能因为复核不可用就放行
                    flags.append("verify_escalation_failed")
                else:
                    flags.append("verify_escalated")
                    report = second
            elif mode == "auto" and not report.all_done:
                sp.set(rules_missing=",".join(report.missing) or "-",
                       escalated=False, note="未完成项全部不可重试，跳过模型复核")
        ok_n = len(report.done_ids)
        sp.set(done=ok_n, missing=len(report.missing),
               missing_ids=",".join(report.missing) or "-")
        if report.degraded:
            sp.degrade("校验器不可用，按接受处理")
        elif not report.all_done:
            sp.set(hint=report.hint or "-")
    if report.degraded:
        flags.append("verify_degraded")
    done = set(report.done_ids)

    # 不可能靠重试修好的任务，就地判失败，别把同一件事买三遍。
    #
    # 典型场景：检索依赖缺失（缺 chromadb/torch）或引擎崩了，规则判"要法条却零命中"，
    # 于是 revise 重跑——但检索还是坏的，重跑 3 轮只是把 3 次模型调用 + 3 次失败检索
    # 又付一遍（实测 2 分钟里有一半耗在这里），最后还是 unfinished。
    # 重试的前提是"再试一次结果可能不同"；引擎不可用不满足这个前提。
    stuck = _unrecoverable(tasks, results, set(report.missing))
    if stuck:
        report = replace(report, missing=[m for m in report.missing if m not in stuck])
        flags.append("retry_skipped:rag_unavailable:" + ",".join(sorted(stuck)))
        trace.append(f"跳过重试 {','.join(sorted(stuck))}：检索不可用，重试不会改变结果")

    new_plan = []
    for t in tasks:
        if t.status == STATUS_SKIPPED:
            new_plan.append(t)
        elif t.id in done:
            new_plan.append(replace(t, status=STATUS_DONE))
        elif t.id in stuck:
            new_plan.append(replace(t, status=STATUS_FAILED))
        else:
            new_plan.append(replace(t, status=STATUS_PENDING))

    ok = sum(1 for t in new_plan if t.status == STATUS_DONE)
    trace.append(f"第 {rounds} 轮校验：{ok}/{len(tasks)} 完成"
                 + ("" if report.all_done else f"｜未完成 {','.join(report.missing) or '-'}"))
    for item in report.items:
        if not item.get("done"):
            trace.append(f"  ✗ {item.get('id')}：{item.get('reason') or '未说明原因'}")
    if report.hint and not report.all_done:
        trace.append(f"  下一轮提示：{report.hint}")
    return {"plan": new_plan, "verify": report, "rounds": rounds,
            "flags": flags, "trace": trace}


def node_revise(state: AgentState, deps: Deps) -> dict:
    """把未完成的任务重置为待执行，并带上校验器给的改进提示。"""
    tasks: list[Task] = list(state.get("plan") or [])
    report: VerifyReport | None = state.get("verify")
    hint = (report.hint if report else "") or ""
    missing = set(report.missing) if report else set()
    if not missing:
        missing = {t.id for t in tasks if t.status == STATUS_PENDING}

    new_plan = []
    for t in tasks:
        if t.id in missing and t.status == STATUS_PENDING:
            new_plan.append(replace(t, hint=hint or t.hint))
        else:
            new_plan.append(t)
    trace = list(state.get("trace") or [])
    trace.append(f"重试未完成任务：{','.join(sorted(missing)) or '（无）'}"
                 + (f"｜提示：{hint[:60]}" if hint else ""))
    event("revise", "orchestration", retry=",".join(sorted(missing)) or "-",
          hint=hint or "-")
    return {"plan": new_plan, "trace": trace}


def _unrecoverable(tasks: list[Task], results: list[TaskResult],
                   missing: set[str]) -> set[str]:
    """挑出"再跑一遍也不会有不同结果"的未完成任务。

    目前只认一种：**要法条的任务，其检索结果是 degraded**（引擎崩了/依赖缺失）。
    这种情况重试只会把同样的失败再买一次。

    刻意不把"库中未命中"算进来：那有可能是检索词不好，换个提示再检一次有意义。
    只看**最后一次**执行结果：早期一次降级不该拦住后面已经修好的重试。
    """
    last: dict[str, TaskResult] = {}
    for r in results:
        last[getattr(r, "task_id", "")] = r
    degraded = {tid for tid, r in last.items() if getattr(r, "rag_degraded", False)}
    return {t.id for t in tasks
            if t.id in missing and t.needs_rag and t.id in degraded}


def latency_exhausted(state: AgentState, deps: Deps) -> bool:
    """剩余时间不够再跑一轮（执行 + 校验）。

    原来的重试只看轮数上限，这是个被低估的延迟源：三轮重试意味着三次模型调用 +
    三次检索，一轮 8 秒就变成 24 秒，而用户能忍的等待是有上限的。时间不够就别
    再 revise 了——带着"未完成"如实收口，比让用户干等更体面。
    """
    return _remaining_ms(state, deps.settings) < int(
        getattr(deps.settings, "min_round_latency_ms", 0) or 0)


def should_debate(state: AgentState, deps: Deps):
    """触发判定：这里只负责从 state 取值，规则本身在 debate/trigger.py（纯函数、可穷举）。"""
    rag_results = list(state.get("rag_results") or [])
    degraded = any(getattr(r, "degraded", False) for r in rag_results
                   if not getattr(r, "skipped", False))
    hits = deps.retriever.merge(rag_results, max_hits=MAX_MERGED_HITS)
    return check_trigger(
        enabled=bool(deps.settings.debate_enabled),
        task_type=state.get("task_type") or TASK_TYPE_GENERAL,
        whitelist=deps.settings.debate_task_types,
        rag_degraded=degraded,
        hit_count=len(hits),
        min_hits=deps.settings.debate_min_hits,
        remaining_budget=_remaining_budget(state),
        min_budget=deps.settings.debate_min_budget_tokens,
        remaining_ms=_remaining_ms(state, deps.settings),
        min_ms=deps.settings.debate_min_latency_ms)


def node_debate(state: AgentState, deps: Deps) -> dict:
    """条件分支：正方 → 反方 → 裁判 → 收敛。node 内部不再判触发，直接交给子图。"""
    trace = list(state.get("trace") or [])
    flags = list(state.get("flags") or [])
    rag_results = list(state.get("rag_results") or [])

    if deps.roles is None:
        trace.append("对抗辩论不可用：未配置模型，按常规路径作答")
        flags.append("debate_skipped:no_client")
        return {"debate": None, "debate_ran": True, "flags": flags, "trace": trace}

    merged = deps.retriever.merge(rag_results, max_hits=MAX_MERGED_HITS)
    budget = dict(state.get("budget") or {})
    budget["remaining"] = _remaining_budget(state)
    budget["rag_degraded"] = any(getattr(r, "degraded", False) for r in rag_results
                                 if not getattr(r, "skipped", False))
    inp = DebateInput(
        question=state.get("question") or "",
        hits=build_hit_refs(merged),
        context_summary=_case_hint(state),
        task_type=state.get("task_type") or TASK_TYPE_GENERAL,
        budget=budget)

    result, reason = run_debate(inp, deps.roles, deps.settings)
    if result is None:
        trace.append(f"对抗辩论未产出（{reason}），按常规路径作答")
        flags.append(f"debate_skipped:{reason}")
    else:
        flags.append("debate_degraded:" + (result.degrade_reason or "-")
                     if result.degraded else "debate_ok")
        trace.append(f"{result.brief()}｜可用法条 {len(inp.hits)} 条"
                     f"｜剩余预算 {budget['remaining']}")
        if result.dropped_arguments or result.dropped_attacks or result.dropped_points:
            trace.append(f"引用闸门丢弃：论点 {result.dropped_arguments}／"
                         f"攻击 {result.dropped_attacks}／争议点 {result.dropped_points}")
        if result.degraded and is_skip_reason(result.degrade_reason):
            trace.append("（未完成完整对抗校验，答复中须如实标注）")
    return {"debate": result, "debate_ran": True, "flags": flags, "trace": trace}


def node_finalize(state: AgentState, deps: Deps) -> dict:
    """汇总：跨任务去重合并法条 → 交给上下文层生成最终答复（这轮才写记忆）。"""
    tasks: list[Task] = list(state.get("plan") or [])
    results: list[TaskResult] = list(state.get("results") or [])
    rag_results: list = list(state.get("rag_results") or [])
    flags = list(state.get("flags") or [])
    errors = list(state.get("errors") or [])
    trace = list(state.get("trace") or [])
    question = state.get("question") or ""

    merged = deps.retriever.merge(rag_results, max_hits=MAX_MERGED_HITS)
    rag_text = render_hits(merged, max_hits=MAX_MERGED_HITS, max_chars=8000)
    extra = (_reference_block(state.get("reference"))
             + _temporal_block(state.get("temporal"))
             + _mode_block(state, deps)
             + _synthesis_block(tasks, results, deps))
    debate: DebateResult | None = state.get("debate")
    if debate is not None:
        extra = _debate_block(debate) + "\n\n" + extra
        trace.append(f"注入争议地图：{len(debate.adjudication.disputed_points) if debate.adjudication else 0} 条"
                     f"｜置信度 {debate.confidence}")
    if not merged:
        degraded = [r for r in rag_results if getattr(r, "degraded", False)]
        if degraded:
            extra = ("【注意】本轮检索服务不可用（" + (degraded[0].reason or "未知原因")
                     + "），没有任何法条原文可引用。答复开头必须写明"
                       "「本次未检索到可直接引用的法规，以下仅为一般性分析，建议咨询律师核实」；"
                       "正文不得出现任何法规名称+条号，不得写成已检索到的依据。\n\n" + extra)
    else:
        # 部分任务检索失败：命中的那些条文可以用，但不能拿它们替代失败任务该有的依据。
        # 少了这条，模型会把"另一个任务查到的条文"顺手安到没查到的结论上。
        degraded = [r for r in rag_results if getattr(r, "degraded", False)]
        if degraded:
            extra = (f"【注意】本轮有 {len(degraded)} 次检索失败（"
                     + (degraded[0].reason or "未知原因")
                     + "），下面只有部分任务拿到了法条。凡是靠失败任务支撑的结论，"
                       "必须说明依据缺失、不得引用未出现过的条号；必要时建议咨询律师。\n\n" + extra)

    # 收口时把仍 pending 的标成 failed：走到这里说明重试预算用完了，
    # 它们既没完成也不会再跑，输出里必须能看出"这是做失败了"而不是"还没开始"
    tasks = [replace(t, status=STATUS_FAILED) if t.status == STATUS_PENDING else t
             for t in tasks]

    answer = ""
    with span("finalize", "orchestration", tasks=len(tasks),
              merged_hits=len(merged)) as sp:
        try:
            out = deps.context.run(TurnInput(question=question, rag_text=rag_text,
                                            extra=extra,
                                            session_id=state.get("session_id") or "default",
                                            turn_id=state.get("turn_id") or "",
                                            meta={"source": "final",
                                                  "flags": [f"flow:{f}" for f in flags],
                                                  "max_tokens": int(
                                                      getattr(deps.settings, "final_max_tokens", 0) or 0),
                                                  "stream_sink": state.get("stream_sink")}),
                                   remember=True, use_history=True)
            answer = out.answer or ""
            usage = dict(getattr(out, "usage", None) or {})
            chat_cfg = getattr(deps.settings, "chat", None)
            limit = int(getattr(chat_cfg, "max_tokens", 0) or 0)
            if answer and _looks_truncated(usage, limit):
                # 撞上限被截断时，模型给的是半句话，但 finish_reason 仍是 stop，
                # 上层没有任何地方会报错——这是最容易悄悄交付缺陷的地方。
                # 所以既留标记，也在正文里明说，别让用户以为这就是完整答复。
                flags.append("answer_truncated")
                trace.append(f"最终答复撞上 max_tokens={limit}，可能被截断")
                answer += ("\n\n（说明：本次答复因长度上限被截断，"
                           "上面未说完的部分可以继续追问。）")
            if not answer:
                errors.extend(out.raw.get("errors") or ["最终答复为空"])
        except Exception as exc:      # noqa: BLE001
            errors.append(f"汇总失败：{type(exc).__name__}: {exc}")

        if not answer:
            answer = _fallback_answer(tasks, results, errors)
            flags.append("final_fallback")
            sp.degrade("模型不可用，用兜底文案出口")
        sp.set(answer_chars=len(answer), rag_chars=len(rag_text),
               unfinished=sum(1 for t in tasks if t.status != STATUS_DONE))

    # 出口终检：答复里出现"《法规》第N条"就必须能映射回一条真实命中。
    # 默认对所有轮次生效——编条号在法律场景里是硬伤，普通答复同样不能编。
    # 只靠提示词劝阻不够：模型在"检索失败但要给出依据"的压力下最容易补一个条号，
    # 这一步是不跟模型商量的机械兜底。`LCA_ANSWER_CHECK=0` 可以关（排障用）。
    guard = deps.settings.answer_citation_check or (
        debate is not None and deps.settings.debate_answer_citation_check)
    if guard and answer:
        answer, fixed = sanitize_answer_citations(answer, merged)
        if fixed:
            flags.append(f"citation_fixed:{fixed}")
            trace.append(f"出口终检：{fixed} 处条号在检索结果中找不到出处，已改为待核提示")

    engine_calls = None
    if deps.retriever is not None:
        try:
            engine_calls = max(0, int(getattr(deps.retriever, "calls", 0) or 0)
                               - int(state.get("rag_calls_base") or 0))
        except (TypeError, ValueError):
            engine_calls = None
    stats = _flow_stats(state, merged_hits=len(merged), engine_calls=engine_calls)
    unfinished = [t for t in tasks if t.status != STATUS_DONE]
    if unfinished:
        flags.append(f"unfinished:{len(unfinished)}")
    budget_ms = int(getattr(deps.settings, "latency_budget_ms", 0) or 0)
    if budget_ms > 0 and stats.elapsed_ms > budget_ms:
        # 用完了延迟预算：不是错误，但要看得到——否则"为什么这轮没重试"永远查不出来
        flags.append(f"latency_over:{stats.elapsed_ms - budget_ms}")
        trace.append(f"延迟预算用尽：{stats.elapsed_ms} ms > {budget_ms} ms，已提前收口")
    output = FlowOutput(
        session_id=state.get("session_id") or "default",
        turn_id=state.get("turn_id") or "",
        question=question, answer=answer,
        trace_id=state.get("trace_id") or "",
        plan=tasks, results=results, verify=state.get("verify"),
        debate=debate,
        stats=stats, flags=list(dict.fromkeys(flags)),
        trace=trace, errors=errors,
        packet=_packet_brief(state.get("packet")))
    trace.append(f"汇总完成：合并法条 {len(merged)} 条，答复 {len(answer)} 字"
                 + (f"｜未完成 {len(unfinished)} 项" if unfinished else ""))
    return {"answer": answer, "stats": stats, "flags": flags, "errors": errors,
            "trace": trace, "output": output}


def node_solo(state: AgentState, deps: Deps) -> dict:
    """单场景直答：一次检索 + 一次生成，直接出答复。

    为什么要有这条路径
    ------------------
    「自行车追尾电动车怎么办」这类问题只有一个争议场景，实测却走了完整链：

        规划 1 次 + 子任务 4 次 + 汇总 1 次 = 6 次模型调用 / 62 s / 27.5k token

    拆成 4 个子任务没有任何收益——子问题并不独立，都要查同一批条文；
    而汇总阶段还要把 4 份分析再重写一遍，等于同一段分析付了两次钱。

    这条路径保留的必要环节一个不少：查询增强（规则，不花钱）、检索、
    出口条号终检、免责声明、写记忆。砍掉的只有"拆任务"和"再汇总"。

    失败即回落：模型不可用时返回 `solo_fallback`，由图退回完整链，
    绝不让"少调几次模型"变成"答不出来"。
    """
    trace = list(state.get("trace") or [])
    flags = list(state.get("flags") or [])
    errors: list[str] = []
    question = state.get("question") or ""

    if deps.client is None or deps.context is None:
        return {"solo_fallback": True,
                "flags": flags + ["solo_fallback:no_client"], "trace": trace}
    # 检索能力压根不可用（未接入/NullEngine）时不走这条：完整链有更细的降级矩阵，
    # 会明确告诉用户"本轮没有任何法条原文"，比在这里硬答一句更负责。
    if deps.retriever is None or not getattr(deps.retriever, "available", True):
        return {"solo_fallback": True,
                "flags": flags + ["solo_fallback:no_retriever"], "trace": trace}

    # 1) 检索：查询增强在 Retriever 内部完成（地域、主题补全都是规则，不调模型）
    res = None
    with span("solo", "orchestration", chars=len(question)) as sp:
        if deps.retriever is not None:
            try:
                res = deps.retriever.search(question, need=True, region_hint=question)
            except Exception as exc:      # noqa: BLE001  检索坏了也要能答
                errors.append(f"单场景检索失败：{type(exc).__name__}: {exc}")
        else:
            flags.append("solo_no_retriever")

        hits = list(getattr(res, "hits", []) or [])[: int(
            getattr(deps.settings, "solo_max_hits", MAX_MERGED_HITS) or MAX_MERGED_HITS)]
        degraded = bool(getattr(res, "degraded", False))
        sp.set(hits=len(hits), degraded=degraded,
               engine_ms=int(getattr(res, "elapsed_ms", 0) or 0))

    if res is not None:
        if degraded:
            trace.append(f"单场景直答：检索不可用（{res.reason}），答复将如实说明无依据")
        elif not hits:
            trace.append("单场景直答：库中未命中，答复将声明无法条依据")
        else:
            trace.append(f"单场景直答：检索「{res.query}」命中 {len(hits)} 条"
                         f"（{res.elapsed_ms}ms）")

    rag_text = render_hits(hits, max_hits=len(hits) or 1, max_chars=6000)
    extra = _solo_block(hits, degraded=degraded, res=res,
                        mode=state.get("consult_mode") or MODE_KNOWLEDGE)

    answer = ""
    usage: dict = {}
    with span("solo_finalize", "orchestration", hits=len(hits)) as sp:
        try:
            out = deps.context.run(
                TurnInput(question=question, rag_text=rag_text, extra=extra,
                          session_id=state.get("session_id") or "default",
                          turn_id=state.get("turn_id") or "",
                          meta={"source": "solo", "no_tools": True,
                                "stream_sink": state.get("stream_sink"),
                                "max_tokens": int(getattr(
                                    deps.settings, "final_max_tokens", 0) or 0)}),
                remember=True, use_history=True)
            answer = out.answer or ""
            usage = dict(getattr(out, "usage", None) or {})
            sp.set(answer_chars=len(answer))
            if not answer:
                errors.extend(out.raw.get("errors") or ["单场景答复为空"])
                sp.degrade("模型未返回内容")
        except Exception as exc:      # noqa: BLE001
            errors.append(f"单场景答复失败：{type(exc).__name__}: {exc}")
            sp.fail(errors[-1])

    if not answer:
        # 模型这一跳挂了：退回完整链，让它按自己的降级矩阵处理
        trace.append("单场景直答未产出内容，回退完整规划链")
        return {"solo_fallback": True, "flags": flags + ["solo_fallback:empty"],
                "errors": errors, "trace": trace}

    if deps.settings.answer_citation_check:
        answer, fixed = sanitize_answer_citations(answer, hits)
        if fixed:
            flags.append(f"citation_fixed:{fixed}")
            trace.append(f"出口终检：{fixed} 处条号在检索结果中找不到出处，已改为待核提示")

    # 2) 观测口径：这条路径就是"1 个任务、1 次模型调用"，如实记成一个任务，
    #    而不是记成 0/0——用户在界面上要能看到"做了什么"。
    task = Task(id="t1", goal="综合回答用户提出的法律问题", needs_rag=True,
                query=(getattr(res, "query", "") or question)[:80],
                done_when="给出明确结论并引用对应法律依据", kind="analysis",
                status=STATUS_DONE, attempts=1)
    result = TaskResult(task_id="t1", round=1,
                        rag_query=getattr(res, "query", "") or "",
                        rag_hits=len(hits), rag_degraded=degraded,
                        rag_skipped=res is None, answer=answer, ok=True)

    engine_calls = None
    if deps.retriever is not None:
        try:
            engine_calls = max(0, int(getattr(deps.retriever, "calls", 0) or 0)
                               - int(state.get("rag_calls_base") or 0))
        except (TypeError, ValueError):
            engine_calls = None
    stats = _flow_stats({"plan": [task], "results": [result], "rounds": 1,
                         "rag_results": [res] if res is not None else [],
                         "rag_calls_base": state.get("rag_calls_base"),
                         "budget": state.get("budget") or {"limit": 0, "used": 0},
                         "t0": state.get("t0"), "debate_ran": False},
                        merged_hits=len(hits), engine_calls=engine_calls)
    stats.task_llm_calls = 1
    budget = _track_usage({"budget": dict(state.get("budget")
                                         or {"limit": 0, "used": 0})}, usage)
    stats.tokens_used = int(budget.get("used") or 0)

    flags.append("solo_route")
    trace.append(f"单场景直答完成：1 次模型调用，{len(answer)} 字")
    output = FlowOutput(
        session_id=state.get("session_id") or "default",
        turn_id=state.get("turn_id") or "", question=question, answer=answer,
        trace_id=state.get("trace_id") or "", plan=[task], results=[result],
        stats=stats, flags=list(dict.fromkeys(flags)), trace=trace, errors=errors,
        packet=_packet_brief(state.get("packet")))
    return {"answer": answer, "output": output, "stats": stats, "plan": [task],
            "results": [result], "flags": list(dict.fromkeys(flags)),
            "errors": errors, "trace": trace, "budget": budget, "rounds": 1,
            "rag_results": ([res] if res is not None else []),
            "solo_fallback": False}


def _solo_block(hits: list, *, degraded: bool, res,
                mode: str = MODE_KNOWLEDGE) -> str:
    """单场景直答的写作约束：一次成稿，不许摊开成分点报告。

    科普与案件在这里也必须分叉：同一个模板会给"杀人犯法吗"配上
    "请补充伤情、时间、金额"，用户只是想知道一条规则。
    """
    lines = [
        "# 单场景直答（本轮只有这一个争议场景，不需要拆分子问题）",
        "1. 直接给结论和可执行步骤，不要写「分析框架」「第一步/第二步」这类目录。",
        "2. 依据只引用下方召回原文里的条文，写明法规全称与条号；",
        "   召回里没有的条号一律不写，宁可不引用。",
        "3. 涉及责任划分、赔偿项目、程序时限时，把「要看什么」和「怎么查」写清楚。",
        "4. 全文 800 字以内，末尾保留系统提示词要求的免责声明。",
    ]
    if mode == MODE_CASE:
        lines.append(
            "5. 本轮是**真实案件咨询**：先用 2–3 句说清根据现有信息已能确定的定性，"
            "再列出只针对本案的 3–5 个关键事实问题（时间经过、伤情/金额、证据、"
            "目前进展），最后展开依据。不要通篇写「无法判断」。")
    else:
        lines.append(
            "5. 本轮是**科普提问**（用户在问规则，不是在讲自己的事）："
            "直接给出完整结论、依据和边界（什么情形会升档/不构成），"
            "**不要输出「需要你补充」清单**，结尾最多一句话提示可以进一步咨询。")
    if degraded:
        lines.append(
            "6. 【必须】本轮检索服务不可用，没有任何法条原文可引用。答复开头必须写明"
            "「本次未检索到可直接引用的法规，以下仅为一般性分析，建议咨询律师核实」，"
            "正文不得出现任何法规名称+条号。")
    elif not hits:
        lines.append(
            "6. 【必须】本轮在库内没有命中相关条文。如需提及具体规定，只能写"
            "「相关规则需核实」，不得写出具体条号，并在结尾建议咨询律师。")
    else:
        titles = []
        for h in hits:
            t = f"《{getattr(h, 'title', '')}》{getattr(h, 'article', '')}".strip()
            if t and t not in titles:
                titles.append(t)
        if titles:
            lines.append("7. 本轮可引用的条文只有：" + "、".join(titles[:8])
                         + "。超出这批的一律视为不可引用。")
    return "\n".join(lines) + "\n\n"


def node_strong(state: AgentState, deps: Deps) -> dict:
    """强实体旁路：法名 + 条号直查原文，只调一次模型，跳过规划/多任务/辩论。

    rt-001 实测走了完整链：plan 3.2s + task 42.9s + finalize 18.0s = 78.2s。
    这条路径把「查条号」变成一次 SQLite 查询，把「写答复」变成一次短输出调用。
    """
    trace = list(state.get("trace") or [])
    flags = list(state.get("flags") or [])
    errors = list(state.get("errors") or [])
    question = state.get("question") or ""
    strong = parse_strong_article(question)

    if (strong is None or deps.client is None or deps.retriever is None
            or not deps.retriever.can_exact_lookup()):
        return {"strong_fallback": True, "flags": flags, "trace": trace}

    with span("strong_article", "orchestration", law=strong.law,
              article=strong.number) as sp:
        res = deps.retriever.exact_lookup(question)
        if res is None or res.degraded or not res.hits:
            sp.degrade("精确条文未命中，回退完整链")
            trace.append("强实体旁路未命中，回退完整规划链")
            return {"strong_fallback": True, "flags": flags, "trace": trace}
        hits = res.hits[:1]
        sp.set(hits=len(hits), engine_ms=res.elapsed_ms)
        trace.append(f"强实体旁路：《{strong.law}》{strong.label}，"
                     f"SQL 命中 {res.elapsed_ms}ms，跳过 BM25/向量/Rerank/规划")

    rag_text = render_hits(hits, max_hits=1, max_chars=2000)
    extra = (
        "# 精确条文快路径\n"
        f"用户明确询问《{strong.law}》{strong.label}。\n"
        "1. 先逐字给出该条原文；原文必须来自下方召回内容，不得改写。\n"
        "2. 再用不超过 250 字说明这条规则在实务中怎么理解。\n"
        "3. 不得引用其他法条、不得扩展无关场景、不得复述检索过程。\n"
        "4. 全文控制在 500 字以内，末尾保留系统提示词要求的免责声明。\n"
    )
    answer = ""
    usage: dict = {}
    with span("strong_finalize", "orchestration", hits=len(hits)) as sp:
        try:
            out = deps.context.run(
                TurnInput(question=question, rag_text=rag_text, extra=extra,
                          session_id=state.get("session_id") or "default",
                          turn_id=state.get("turn_id") or "",
                          meta={"source": "strong", "no_tools": True,
                                "stream_sink": state.get("stream_sink"),
                                "max_tokens": int(getattr(
                                    deps.settings, "strong_max_tokens", 0) or 0)}),
                remember=True, use_history=False)
            answer = out.answer or ""
            usage = dict(getattr(out, "usage", None) or {})
            sp.set(answer_chars=len(answer))
        except Exception as exc:      # noqa: BLE001
            errors.append(f"强实体答复失败：{type(exc).__name__}: {exc}")
            sp.fail(errors[-1])

    if not answer:
        answer = f"《{strong.law}》{strong.label}：\n{hits[0].text}"
        answer += ("\n\n> ⚠️ 免责提示：本内容仅为法律科普参考，不构成律师执业意见，"
                   "不具备法律效力，如情况复杂，建议线下咨询执业律师。")
        flags.append("strong_fallback_text")

    if deps.settings.answer_citation_check:
        answer, fixed = sanitize_answer_citations(answer, hits)
        if fixed:
            flags.append(f"citation_fixed:{fixed}")

    engine_calls = None
    if deps.retriever is not None:
        try:
            engine_calls = max(0, int(getattr(deps.retriever, "calls", 0) or 0)
                               - int(state.get("rag_calls_base") or 0))
        except (TypeError, ValueError):
            engine_calls = None
    stats = _flow_stats(state, merged_hits=len(hits), engine_calls=engine_calls)
    stats.task_llm_calls = 1
    budget = dict(state.get("budget") or {"limit": 0, "used": 0})
    budget = _track_usage({"budget": budget}, usage)
    stats.tokens_used = int(budget.get("used") or 0)
    flags.append("strong_article_bypass")
    trace.append(f"强实体旁路完成：1 次模型调用，{len(answer)} 字")

    output = FlowOutput(
        session_id=state.get("session_id") or "default",
        turn_id=state.get("turn_id") or "", question=question, answer=answer,
        trace_id=state.get("trace_id") or "", plan=[], results=[],
        stats=stats, flags=list(dict.fromkeys(flags)), trace=trace, errors=errors,
        packet=_packet_brief(state.get("packet")))
    return {"answer": answer, "output": output, "stats": stats, "flags": flags,
            "errors": errors, "trace": trace, "budget": budget,
            "rag_results": list(state.get("rag_results") or []) + [res],
            "strong_fallback": False}


def node_reject(state: AgentState, deps: Deps) -> dict:
    """被内容安全拦截：直接出口，不进规划（省一次模型调用，也避免被拦内容进上下文）。"""
    answer = state.get("answer") or "这个请求我不能处理。"
    stats = _flow_stats(state)
    event("reject", "orchestration", status="skipped",
          reason="内容安全拦截，未进入规划")
    output = FlowOutput(
        session_id=state.get("session_id") or "default",
        turn_id=state.get("turn_id") or "", question=state.get("request") or "",
        answer=answer, blocked=True, stats=stats,
        trace_id=state.get("trace_id") or "",
        flags=list(dict.fromkeys(state.get("flags") or [])),
        trace=list(state.get("trace") or []), errors=list(state.get("errors") or []),
        packet=_packet_brief(state.get("packet")))
    return {"output": output}


def node_fast(state: AgentState, deps: Deps) -> dict:
    """寒暄/澄清快速出口：零模型、零检索、零辩论，但仍留 trace 与免责声明。"""
    kind = detect_fast(state.get("request") or state.get("question") or "")
    answer = (
        "你好，我是法律咨询助手，可以帮你分析劳动争议、合同纠纷、婚姻家事等问题。"
        "请描述具体情况（时间、金额、相关约定），我会依据检索到的法条给出分析。\n\n"
        "> ⚠️ 免责提示：本内容仅为法律科普参考，不构成律师执业意见。"
    ) if kind == FAST_CLARIFY else (
        "你好，有什么法律问题可以帮你？请尽量说清楚时间、金额和相关约定。\n\n"
        "> ⚠️ 免责提示：本内容仅为法律科普参考，不构成律师执业意见。"
    )
    stats = _flow_stats(state)
    flags = list(dict.fromkeys([*(state.get("flags") or []), f"fast_path:{kind}"]))
    with span("fast", "orchestration", kind=kind, llm_calls=0) as sp:
        sp.set(answer_chars=len(answer))
    trace = list(state.get("trace") or [])
    trace.append(f"入口快速路径（{kind}）：未调用模型、未检索、未规划")
    event("fast_path", "orchestration", kind=kind)
    output = FlowOutput(
        session_id=state.get("session_id") or "default",
        turn_id=state.get("turn_id") or "",
        question=state.get("request") or "", answer=answer,
        trace_id=state.get("trace_id") or "", stats=stats, flags=flags,
        trace=trace, errors=list(state.get("errors") or []),
        packet=_packet_brief(state.get("packet")))
    return {"output": output, "answer": answer, "flags": flags, "trace": trace}


# --------------------------------------------------------------------- 组装细节
def _pick_task_type(tasks: list[Task], whitelist) -> str:
    """从计划里挑出"最需要评断"的那类任务，作为本轮是否辩论的依据。

    取第一个落在白名单里的：一轮里同时有"整理材料"和"评估争议"时，
    该由后者决定要不要辩——前者辩不出东西，但它不该否掉后者。
    """
    allowed = tuple(whitelist or ())
    for t in tasks:
        if t.task_type and t.task_type != TASK_TYPE_GENERAL and t.task_type in allowed:
            return t.task_type
    return TASK_TYPE_GENERAL


def _debate_block(debate: DebateResult) -> str:
    """把争议地图渲染成合成提示词的一块。**只摆事实，不替模型下结论。**

    这里刻意不做任何"整理"：争议点数量、置信度档位都原样传下去。
    一旦在这一层动了手（合并两条、把"低"说成"中"），
    代码算出来的置信度就白算了，用户看到的东西也不再可审计。
    """
    adj = debate.adjudication
    lines = ["【对抗审查结果】以下是正反两方逐条交锋后由裁判归纳的争议地图，"
             "它不是判决，也不代表任何一方胜诉的可能性。"]
    if adj is None:
        lines.append("（裁判未能给出可用争议地图，本项未完成完整对抗校验。）")
    else:
        if adj.agreed_facts:
            lines.append("已确认的共同事实：")
            lines.extend(f"- {x}" for x in adj.agreed_facts)
        if adj.disputed_points:
            lines.append("争议焦点（逐条保留，不得合并、不得增删）：")
            for i, p in enumerate(adj.disputed_points, 1):
                cites = "、".join(p.cited_hit_ids) or "无"
                lines.append(f"{i}. 〔{p.severity}〕{p.description}")
                lines.append(f"   正方观点：{p.advocate_view or '（未说明）'}")
                lines.append(f"   反方观点：{p.challenger_view or '（未说明）'}")
                lines.append(f"   涉及依据：{cites}")
        if adj.unresolved:
            lines.append("尚未查清、需要当事人补充的问题：")
            lines.extend(f"- {x}" for x in adj.unresolved)
        lines.append(f"争议地图完整度：{debate.confidence}"
                     "（由规则按致命争点、丢弃 attack、论据数量算出，"
                     "不是胜诉概率，不得换算成百分比）")
    if debate.degraded:
        lines.append(f"【注意】本次对抗校验未完整跑完（{debate.degrade_reason}）。"
                     "答复中必须如实说明该部分未经完整对抗校验，"
                     "不得表述为已完成全部校验。")
    lines.append("【写作要求】上述争议点必须逐条出现在答复里，顺序与数量都不得改动；"
                 "不得给出胜诉率、赢面或任何一方的胜负判断。")
    return "\n".join(lines)


def _mode_block(state: AgentState, deps: Deps) -> str:
    """本轮咨询类型的答复形态约束（科普 / 案件），拼在 synthesize 提示词里。

    一段话解决的是"模板错配"：科普问句不该长出"需要你补充"的案情表，
    真实案件也不该整篇都是"无法判断"。约束来自 data/prompts/answer_*.md，
    改文案不用碰逻辑。
    """
    mode = state.get("consult_mode") or MODE_KNOWLEDGE
    try:
        text = deps.prompts.answer_for(mode)
    except (FileNotFoundError, AttributeError):
        return ""
    return (text.strip() + "\n\n") if text else ""


def _temporal_block(temporal: dict | None) -> str:
    """历史题的硬约束，拼在 synthesize 提示词最前面。

    单纯把已废止法召回还不够：模型很容易写「方向一致，所以现在也可以这么算」。
    这句在提示词里必须是最显眼的位置之一，否则时间边界会被通用法理盖过去。
    """
    if not temporal or temporal.get("time_scope") != "historical":
        return ""
    year = int(temporal.get("year") or 0)
    when = f"{year} 年" if year else "用户所述的历史时点"
    return (
        "# 时间口径硬约束（最高优先级）\n"
        f"用户问的是「{when}当时」与「现在」的法律适用差异。\n"
        "1. 答复必须明确区分：当时适用什么法、现在适用什么法、旧法是否已废止。\n"
        "2. 禁止用现行法直接评价过去发生的事实；禁止写「方向一致所以可以套用」。\n"
        "3. 若召回里有已废止法，只能作为历史依据引用，必须标注当时有效/现已废止。\n"
        "4. 若历史法不在本轮召回里，必须明确说「本次资料未覆盖该历史版本」，"
        "不得凭记忆补条号。\n\n"
    )


def _reference_block(reference: dict | None) -> str:
    if not reference:
        return ""
    return reference.get("block") or ""


def _resolved_question(question: str, reference: dict | None) -> str:
    """给 planner / 检索用的问题文本，不改 state.question，避免污染会话记忆。"""
    block = _reference_block(reference)
    return (block + "\n【用户当前问题】\n" + (question or "")) if block else (question or "")


def _case_hint(state: AgentState) -> str:
    packet = state.get("packet")
    if packet is None:
        return ""
    hint = getattr(packet, "case_hint", None) or {}
    qs = getattr(packet, "questions", None) or []
    bits = []
    for key in ("parties", "timeline", "key_facts", "legal_domain", "intent"):
        v = hint.get(key)
        if not v:
            continue
        if isinstance(v, list):
            items = [str(x) if not isinstance(x, dict) else
                     f"{x.get('time', '')} {x.get('event', '')}".strip() for x in v]
            bits.append(f"{key}：" + "；".join(i for i in items if i))
        else:
            bits.append(f"{key}：{v}")
    if qs:
        bits.append("识别出的小问：" + "；".join(qs[:5]))
    return "\n".join(bits)


def _task_question(task: Task, question: str, dep_results: list[TaskResult],
                   temporal: dict | None = None,
                   reference: dict | None = None) -> str:
    parts = [f"【本轮子任务】{task.goal}"]
    if reference:
        parts.append(_reference_block(reference).strip())
    if temporal and temporal.get("time_scope") == "historical":
        year = temporal.get("year") or 0
        parts.append(
            f"【时间范围】用户询问的是历史时点{f'{year} 年' if year else ''}，"
            "必须区分当时适用法与现行法；禁止用现行法直接评价过去事实，"
            "禁止把已废止法写成现行有效。")
    if task.done_when:
        parts.append(f"【完成标准】{task.done_when}")
    if question:
        parts.append(f"【用户原始问题】\n{question}")
    if dep_results:
        blocks = [f"[{r.task_id}]\n{r.digest(360)}" for r in dep_results]
        parts.append("【前置任务结论（可直接引用）】\n" + "\n\n".join(blocks))
    if task.hint:
        parts.append(f"【上一轮未通过的原因与改进要求】\n{task.hint}")
    parts.append("【输出要求】只完成上面这一个子任务：给出可直接用于最终答复的要点式结论，"
                 "需要法条时写明法规名称与条号。不要输出完整答复、不要写免责声明"
                 "（免责声明由最终答复统一添加），不要复述用户原话。")
    return "\n\n".join(parts)


def _rag_text_for(rag) -> str:
    """把检索状态翻译成给模型看的话。

    "不可用"和"没命中"必须分开说：前者是系统没跑起来，后者是库里确实没有。
    都写成"未命中"，模型会以为知识库查过了、只是没有相关条文，然后就凭记忆写法条。
    """
    if rag is None or rag.skipped:
        return ("（本子任务不需要检索法条，未执行检索。若你认为需要法条依据，"
                "请明确说明需要另行检索，不要凭印象引用条号。）")
    if rag.degraded:
        return (f"（检索服务不可用：{rag.reason}。本轮没有任何法条原文可引用。"
                f"凡引用具体法条必须标注【待核验】，并提示用户核实现行文本，"
                f"不得表述为「已检索到的依据」。）")
    return rag.to_text(max_hits=4, max_chars=5000)       # 命中为空时返回空串，由上下文层提示"未命中"


def _synthesis_block(tasks: list[Task], results: list[TaskResult], deps: Deps) -> str:
    head = deps.prompts.synthesize
    by_id = {r.task_id: r for r in results}
    lines = [head, "", "【各子任务结果】"]
    for t in tasks:
        r = by_id.get(t.id)
        mark = "已完成" if t.status == STATUS_DONE else (
            "跳过" if t.status == STATUS_SKIPPED else "未完成")
        rag = ""
        if r is not None:
            rag = ("未检索" if r.rag_skipped
                   else ("检索不可用" if r.rag_degraded else f"检索 {r.rag_hits} 条"))
        body = r.digest(700) if r else ("（未执行：依赖任务未完成）"
                                        if t.status == STATUS_SKIPPED else "（未执行）")
        lines.append(f"\n### {t.id}｜{mark}｜{t.goal}\n{body}")
        if rag:
            lines.append(f"（依据情况：{rag}）")
        if mark != "已完成":
            lines.append("↑ 这一项没做完，最终答复里必须如实告知用户，不要写成已完成。")
    return "\n".join(lines)


def _fallback_answer(tasks: list[Task], results: list[TaskResult], errors: list[str]) -> str:
    """模型完全不可用时的兜底：只说做了什么、缺什么，不给法律结论（免得凭空生成）。"""
    by_id = {r.task_id: r for r in results}
    done = [t for t in tasks if t.status == STATUS_DONE]
    undone = [t for t in tasks if t.status != STATUS_DONE]
    parts = ["抱歉，本轮没能生成完整答复（模型或检索暂时不可用）。"]
    if done:
        parts.append("\n已完成的阶段：")
        for t in done:
            r = by_id.get(t.id)
            parts.append(f"· {t.goal}" + (f"：{r.digest(160)}" if r else ""))
    if undone:
        parts.append("\n尚未完成：")
        for t in undone:
            parts.append(f"· {t.goal}")
    if errors:
        parts.append("\n技术原因：" + "；".join(errors[:3]))
    parts.append("\n建议稍后重试；如情况紧急，请携带材料线下咨询执业律师。")
    return "\n".join(parts)


def _flow_stats(state: AgentState, *, merged_hits: int = 0,
                engine_calls: int | None = None) -> FlowStats:
    tasks: list[Task] = list(state.get("plan") or [])
    results: list[TaskResult] = list(state.get("results") or [])
    rag_results: list = list(state.get("rag_results") or [])
    return FlowStats(
        tasks_total=len(tasks),
        tasks_done=sum(1 for t in tasks if t.status == STATUS_DONE),
        tasks_failed=sum(1 for t in tasks if t.status in (STATUS_FAILED, STATUS_SKIPPED)),
        rounds=int(state.get("rounds") or 0),
        # 检索口径：优先用"引擎真实被调用的次数"（含预取）。
        # 加了预取之后执行阶段基本全部命中缓存，若只看非缓存的 rag_results，
        # 会出现"检索 0 次却答出了法条"的怪现象。拿不到引擎计数时退回旧口径。
        rag_calls=(int(engine_calls) if engine_calls is not None
                   else sum(1 for r in rag_results if not r.skipped and not r.cached)),
        rag_cached=sum(1 for r in rag_results if r.cached),
        rag_hits=merged_hits,
        task_llm_calls=len(results),
        tokens_used=_budget_used(state),
        debate_ran=bool(state.get("debate_ran")),
        debate_degraded=bool(getattr(state.get("debate"), "degraded", False)),
        elapsed_ms=int((time.perf_counter() - float(state.get("t0") or time.perf_counter())) * 1000),
    )


def _packet_brief(packet) -> dict:
    if packet is None:
        return {}
    try:
        guard = dict(getattr(packet, "guard", None) or {})
        return {"content_mode": packet.content_mode,
                "chars": len(packet.text or ""),
                "guard": {"blocked": packet.blocked,
                          "off_topic": bool(guard.get("off_topic")),
                          "category": guard.get("category") or "",
                          "mode": guard.get("mode"),
                          "risk_tags": guard.get("risk_tags") or []},
                "dedup": (packet.dedup or {}).get("status")}
    except AttributeError:
        return {}
