# -*- coding: utf-8 -*-
"""LangGraph 编排 + 门面。

    START ─ prepare ─ llm ─(要工具)─ tools ─┐
                       │                   └→ llm
                       ├─(轮数用尽)─ wrap_up ─→ llm
                       └─(有答案)──────────────→ finalize ─ END

对外只暴露 AgentContextLayer：
    layer = AgentContextLayer()
    out = layer.run(TurnInput(question=..., rag_text=..., session_id="s1"))

上一层的接口约定：`question` 直接取 user_input 层的 EntryPacket.text，
`rag_text` 取检索层拼好的召回纯文本——本层不解析它们的内部结构。
"""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from lca_core.trace import span

from .context import (BuiltContext, ContextBuilder, PromptBook, dump_messages,
                      system_hash)
from .memory import MemoryStore
from .nodes import (CtxState, Deps, build_deps, node_finalize, node_llm,
                    node_prepare, node_tools, node_wrap_up, reset_state)
from .tools import ToolBox
from .types import ContextStats, TurnInput, TurnOutput


def build_graph(deps: Deps):
    deps.ensure()
    g = StateGraph(CtxState)

    g.add_node("prepare", partial(node_prepare, deps=deps))
    g.add_node("llm", partial(node_llm, deps=deps))
    g.add_node("tools", partial(node_tools, deps=deps))
    g.add_node("wrap_up", partial(node_wrap_up, deps=deps))
    g.add_node("finalize", partial(node_finalize, deps=deps))

    g.add_edge(START, "prepare")
    g.add_edge("prepare", "llm")

    def after_llm(state: CtxState) -> str:
        if state.get("force_final"):
            return "finalize"
        last = (state.get("messages") or [{}])[-1]
        if not last.get("tool_calls"):
            return "finalize"
        limit = deps.settings.context_tool_rounds
        if int(state.get("rounds") or 0) >= limit:
            return "wrap_up" if int(state.get("wrap_ups") or 0) < 1 else "finalize"
        return "tools"

    g.add_conditional_edges("llm", after_llm,
                            {"tools": "tools", "wrap_up": "wrap_up",
                             "finalize": "finalize"})
    g.add_edge("tools", "llm")
    g.add_edge("wrap_up", "llm")
    g.add_edge("finalize", END)

    return g.compile()


class AgentContextLayer:
    """上下文层门面：一次 run 就是一轮完整的「压缩 → 送模型 → 工具 → 存档」。"""

    def __init__(self, deps: Deps | None = None, settings=None, client=None,
                 toolbox: ToolBox | None = None, store: MemoryStore | None = None,
                 prompts: PromptBook | None = None, memory_dir=None):
        if deps is not None:
            self.deps = deps.ensure()
        else:
            if memory_dir is not None:
                from lca_core.config import build_settings
                settings = settings or build_settings(memory_dir=str(memory_dir))
            self.deps = build_deps(settings=settings, client=client, toolbox=toolbox,
                                   store=store, prompts=prompts)
        self.graph = build_graph(self.deps)

    # ------------------------------------------------------------------ 主入口
    def run(self, turn: TurnInput | str, *, remember: bool = True,
            use_history: bool = True, **kwargs) -> TurnOutput:
        """跑一轮。

        remember=False    不写长期记忆（编排层的子任务用：一轮用户提问只留一条存档）
        use_history=False 不回放历史、也不读摘要（子任务用小窗口，案情由 question 带进来）
        """
        if isinstance(turn, str):
            turn = TurnInput(question=turn, **kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                setattr(turn, k, v)
        turn.meta["remember"] = remember
        turn.meta["use_history"] = use_history
        with span("context", "agent_context", session=turn.session_id,
                  remember=remember, history=use_history) as sp:
            out = self.graph.invoke(reset_state(turn))
            output: TurnOutput | None = out.get("output")
            if output is None:                       # 兜底：图没走完也要给出可读结果
                output = TurnOutput(turn_id=turn.turn_id, answer="",
                                    flags=["graph_no_output"],
                                    stats=out.get("stats") or ContextStats())
            output.raw = {"trace": list(out.get("trace") or []),
                          "errors": list(out.get("errors") or []),
                          "built": out.get("built")}
            sp.set(chars=len(output.answer or ""),
                   tools=len(output.tool_records or []),
                   flags=len(output.flags or []))
        return output

    def chat(self, question: str, *, rag_text: str = "", session_id: str = "default",
             turn_id: str = "", meta: dict | None = None) -> TurnOutput:
        """最常用的调用形态：一句话 + 本轮召回文本。"""
        return self.run(TurnInput(question=question, rag_text=rag_text,
                                  session_id=session_id, turn_id=turn_id,
                                  meta=meta or {}))

    # ------------------------------------------------------------------ 观测
    def build_context(self, turn: TurnInput | str, **kwargs) -> BuiltContext:
        """只组装不调模型：排查"上下文里到底塞了什么"用这个。"""
        if isinstance(turn, str):
            turn = TurnInput(question=turn, **kwargs)
        return self.deps.builder.build(turn)

    def history(self, session_id: str = "default") -> list:
        return self.deps.store.load_turns(session_id)

    def summary(self, session_id: str = "default") -> dict:
        return self.deps.store.load_summary(session_id)

    def summaries(self, session_id: str = "default") -> list[dict]:
        """分段摘要（每段带 summary_id 与它覆盖的轮次区间）。"""
        return self.deps.store.load_summaries(session_id)

    def stats(self, session_id: str = "default") -> dict:
        return {
            "memory": self.deps.store.stats(session_id),
            "toolbox": {"available": bool(self.deps.toolbox and self.deps.toolbox.available),
                        "tools": self.deps.toolbox.names() if self.deps.toolbox else []},
            "chat": {"available": self.deps.client is not None,
                     "model": self.deps.client.cfg.model if self.deps.client else ""},
            "context": {"keep_recent": self.deps.settings.context_keep_recent,
                        "summary_chars": self.deps.settings.context_summary_max_chars,
                        "summary_segment_chars":
                            self.deps.settings.context_summary_segment_chars,
                        "max_rag_chars": self.deps.settings.context_max_rag_chars,
                        "tool_rounds": self.deps.settings.context_tool_rounds,
                        "replay_tool_chars":
                            self.deps.settings.context_replay_tool_chars},
            "system_hash": system_hash(self.deps.prompts.system()),
        }

    def trace(self, turn: TurnInput | str, show_messages: bool = False, **kwargs) -> str:
        if isinstance(turn, str):
            turn = TurnInput(question=turn, **kwargs)
        out = self.run(turn)
        lines = [f"轮次：{out.turn_id}｜{out.stats.brief()}"]
        lines.extend(f"· {t}" for t in (out.raw.get("trace") or []))
        for e in out.raw.get("errors") or []:
            lines.append(f"! {e}")
        if show_messages:
            lines.append("\n—— 发给模型的消息 ——")
            lines.append(dump_messages(out.messages))
        return "\n".join(lines)
