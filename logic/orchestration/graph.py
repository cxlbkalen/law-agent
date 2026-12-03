# -*- coding: utf-8 -*-
"""LangGraph 装配 + 门面：plan-and-execute 的全流程在这张图里跑完。

图（也是这份代码的文档）：

    START
      │
      ▼
    intake ──被内容安全拦截──► reject ─────────────────────────► END
      │
      ▼
    plan  （模型拆子任务，JSON）
      │
      ▼
    dispatch ◄──────────────────────────────┐
      │ 有可跑任务                            │
      ▼                                      │
    execute （该任务需要检索才检索）           │
      │                                      │
      └──────────► dispatch                  │
                     │ 队列空                 │
                     ▼                       │
                   verify ──未完成且轮数<3──► revise
                     │
                     └─全完成 / 轮数用尽──► finalize ──► END

三条边是这份设计的核心：
  · dispatch → execute 是"一次只跑一个任务"，而不是批量跑完再看效果；
  · execute → dispatch 回到调度，让"依赖已完成"的任务在下一圈就能跑；
  · verify → revise → dispatch 是重试回路，`rounds` 到了上限就强制收口，
    未完成的如实写进最终答复，绝不假装成功。
"""
from __future__ import annotations

import uuid
from functools import partial, wraps

from langgraph.graph import END, START, StateGraph

from lca_core import trace as T
from lca_core.trace import use_trace

from . import nodes as N
from .fastpath import detect_fast, detect_solo
from .nodes import AgentState, Deps, build_deps, reset_state
from .types import FlowOutput
from retrieval.exact import parse_strong_article


def _traced(fn):
    """给节点套一层 trace 重绑定。

    `graph.invoke()` 正常是同线程跑的，contextvar 够用；但 LangGraph 换了执行器
    （或节点里用了 threadpool）就会丢上下文，那时 trace 会静默停止记录。
    按 state 里的 trace_id 重新捞回来，成本是一次字典查表。
    """

    @wraps(fn)
    def wrapper(state: AgentState, **kwargs):
        with use_trace(state.get("trace_id") or ""):
            return fn(state, **kwargs)

    return wrapper


def build_graph(deps: Deps):
    deps.ensure()
    g = StateGraph(AgentState)

    g.add_node("intake", partial(_traced(N.node_intake), deps=deps))
    g.add_node("plan", partial(_traced(N.node_plan), deps=deps))
    g.add_node("dispatch", partial(_traced(N.node_dispatch), deps=deps))
    g.add_node("execute", partial(_traced(N.node_execute), deps=deps))
    g.add_node("verify", partial(_traced(N.node_verify), deps=deps))
    g.add_node("revise", partial(_traced(N.node_revise), deps=deps))
    g.add_node("debate", partial(_traced(N.node_debate), deps=deps))
    g.add_node("finalize", partial(_traced(N.node_finalize), deps=deps))
    g.add_node("reject", partial(_traced(N.node_reject), deps=deps))
    g.add_node("fast", partial(_traced(N.node_fast), deps=deps))
    g.add_node("solo", partial(_traced(N.node_solo), deps=deps))
    g.add_node("strong", partial(_traced(N.node_strong), deps=deps))

    g.add_edge(START, "intake")

    def after_intake(state: AgentState) -> str:
        if state.get("blocked"):
            return "reject"
        q = state.get("question") or state.get("request") or ""
        # 寒暄/澄清在入口就收口：省掉 3–5 次串行模型调用
        if detect_fast(q):
            return "fast"
        # 强实体（法名+条号）排在单场景之前：它连检索都不用做，只查 SQLite
        can_exact = (deps.retriever is not None
                     and deps.retriever.can_exact_lookup())
        if parse_strong_article(q) is not None and can_exact:
            return "strong"
        # 单场景咨询：一个问题只有一个争议场景，拆任务纯属开销（实测 6 次调用/62s）
        if (getattr(deps.settings, "solo_route", True)
                and detect_solo(q)):
            return "solo"
        return "plan"

    def after_solo(state: AgentState) -> str:
        """单场景直答失败（模型不可用/空产出）就地退回完整链，不留白屏。"""
        return "plan" if state.get("solo_fallback") else END

    def after_strong(state: AgentState) -> str:
        return "plan" if state.get("strong_fallback") else END

    def after_dispatch(state: AgentState) -> str:
        return "execute" if (state.get("current") or "") else "verify"

    def after_verify(state: AgentState) -> str:
        report = state.get("verify")
        if report is not None and report.all_done:
            return _exit(state)
        if int(state.get("rounds") or 0) >= deps.max_rounds:
            return _exit(state)          # 轮数用尽：带着未完成项收口
        if report is not None and not report.missing:
            return _exit(state)
        if N.latency_exhausted(state, deps):
            # 时间预算已经不够再跑一轮：不再 revise，直接收口并在统计里标出来。
            # 这一条比轮数上限更早触发是常态——真调模型时一轮远不止 1 秒。
            return _exit(state)
        return "revise"

    def _exit(state: AgentState) -> str:
        """收口前的唯一岔路：够条件就先去辩一轮，辩完（或跳过）再汇总。

        只在**准备收口**时判一次，不会出现 verify→debate→verify 的回路；
        `debate_ran` 是第二道保险，防止将来改边时不小心绕回来。
        """
        if state.get("debate_ran"):
            return "finalize"
        return "debate" if N.should_debate(state, deps) else "finalize"

    g.add_conditional_edges("intake", after_intake,
                            {"reject": "reject", "fast": "fast",
                             "strong": "strong", "solo": "solo", "plan": "plan"})
    g.add_conditional_edges("solo", after_solo, {"plan": "plan", END: END})
    g.add_conditional_edges("strong", after_strong,
                            {"plan": "plan", END: END})
    g.add_edge("plan", "dispatch")
    g.add_conditional_edges("dispatch", after_dispatch,
                            {"execute": "execute", "verify": "verify"})
    g.add_edge("execute", "dispatch")
    g.add_conditional_edges("verify", after_verify,
                            {"finalize": "finalize", "revise": "revise",
                             "debate": "debate"})
    g.add_edge("revise", "dispatch")
    g.add_edge("debate", "finalize")
    g.add_edge("finalize", END)
    g.add_edge("reject", END)
    g.add_edge("fast", END)

    return g.compile()


class LegalAgent:
    """整个法律咨询 Agent 的门面：一句请求进，一份 FlowOutput 出。

        agent = LegalAgent()
        out = agent.run("公司拖欠我三个月工资，能仲裁吗", session_id="u1")
        print(out.answer)
        print([t.goal for t in out.unfinished])
    """

    def __init__(self, deps: Deps | None = None, settings=None, client=None,
                 entry=None, context=None, retriever=None, planner=None,
                 max_rounds: int | None = None, max_tasks: int | None = None):
        if deps is not None:
            self.deps = deps.ensure()
        else:
            self.deps = build_deps(settings=settings, client=client, entry=entry,
                                   context=context, retriever=retriever,
                                   planner=planner, max_rounds=max_rounds,
                                   max_tasks=max_tasks)
        self.graph = build_graph(self.deps)

    # ------------------------------------------------------------------ 主入口
    def run(self, request: str, *, session_id: str = "default",
            turn_id: str = "", stream_sink=None, trace_id: str = "") -> FlowOutput:
        """一句请求进，一份 FlowOutput 出。整轮包在一条 trace 里。

        `turn_id` 与 `trace_id` 由调用方或这里统一生成并向下透传：输入层、
        上下文层、编排层的子任务都用同一个 id，否则一次对话在日志里会
        变成三个不同身份的轮次，串不起来。Web 层会预先生成两者，
        这样"在 trace 建起来之前就失败"的请求也能被日志关联。
        """
        sid = session_id or "default"
        tid = (turn_id or "").strip() or ("t_" + uuid.uuid4().hex[:12])

        with T.turn(session_id=sid, turn_id=tid, trace_id=trace_id,
                    name="legal_consult") as tr:
            state = reset_state(request, session_id=sid, turn_id=tid,
                               trace_id=tr.trace_id,
                               token_budget=int(getattr(self.deps.settings, "token_budget", 0) or 0),
                               rag_calls_base=int(getattr(self.deps.retriever, "calls", 0) or 0),
                               stream_sink=stream_sink)
            result = self.graph.invoke(state)
            out: FlowOutput | None = result.get("output")
            if out is None:                 # 兜底：图异常也要有可读结果
                out = FlowOutput(session_id=sid, turn_id=tid, question=request,
                                 answer="", flags=["graph_no_output"],
                                 trace=list(result.get("trace") or []),
                                 errors=list(result.get("errors") or []))
            if not out.trace:
                out.trace = list(result.get("trace") or [])
            out.trace_id = tr.trace_id if tr.enabled else ""
            unfinished = len(out.unfinished)
            tr.finish("blocked" if out.blocked else ("ok" if out.ok else "empty"),
                      turn=tid, blocked=out.blocked, answer_chars=len(out.answer or ""),
                      tasks=len(out.plan), unfinished=unfinished,
                      rounds=out.stats.rounds, rag_calls=out.stats.rag_calls,
                      llm_calls=out.stats.task_llm_calls)
        return out

    def ask(self, question: str, **kwargs) -> FlowOutput:
        return self.run(question, **kwargs)

    # ------------------------------------------------------------------ 只规划
    def preview_plan(self, request: str, *, session_id: str = "default") -> dict:
        """不执行、不调生成：只看输入层与规划结果，排查"为什么这么拆"。"""
        trace: list[str] = []
        question = request
        packet = None
        blocked = False
        if self.deps.entry is not None:
            from user_input import IngressRequest
            packet = self.deps.entry.run(IngressRequest(text=request, session_id=session_id))
            question = (packet.text or packet.display_text or request).strip()
            blocked = packet.blocked
            trace.append(packet.brief())
        if blocked:
            return {"blocked": True, "question": question,
                    "plan": [], "trace": trace}
        case_hint = N._case_hint({"packet": packet})
        tasks, flags = self.deps.planner.plan(question, case_hint=case_hint)
        trace.append(f"规划 {len(tasks)} 个任务")
        return {"blocked": False, "question": question,
                "plan": [t.to_dict() for t in tasks], "flags": flags, "trace": trace}

    # ------------------------------------------------------------------ 观测
    def trace(self, request: str, *, session_id: str = "default") -> str:
        out = self.run(request, session_id=session_id)
        lines = [f"结果：{out.brief()}"]
        lines.extend(f"· {t}" for t in out.trace)
        for e in out.errors:
            lines.append(f"! {e}")
        return "\n".join(lines)

    def stats(self) -> dict:
        retr = self.deps.retriever.stats() if self.deps.retriever else {}
        return {
            "chat": {"available": self.deps.client is not None,
                     "model": getattr(getattr(self.deps.client, "cfg", None), "model", "")},
            "entry": {"available": self.deps.entry is not None},
            "retrieval": retr,
            "limits": {"max_rounds": self.deps.max_rounds,
                       "max_tasks": self.deps.max_tasks},
        }
