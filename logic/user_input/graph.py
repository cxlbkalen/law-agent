# -*- coding: utf-8 -*-
"""LangGraph 编排：把输入层五个节点接成一张图。

    START ─ collect ─(需要视觉)─ vision ─┐
              │                        ├─ assemble ─ guard ─(拦)─ reject ─ END
              └────────(不需要)────────┘                     │
                                                        (放行) dedup ─ finalize ─ END

guard 一个节点给两种结论："能不能说"（安全）与"该不该我答"（是否法律问题）。
两者共用 reject 出口，但话术不同：安全拦截说"这个请求我不能协助"，
领域不符说"我只处理法律问题"。判定在同一次模型调用里完成，不额外多花钱。

对外只暴露 EntryLayer：一个 run() 吃 IngressRequest，吐 EntryPacket。
后面接检索/推理时，把 EntryPacket.text 作为下一张图的输入即可，不改这里。
"""
from __future__ import annotations

import time
from functools import partial

from langgraph.graph import END, START, StateGraph

from .nodes import (Deps, IngressState, build_deps, node_assemble, node_collect,
                    node_dedup, node_finalize, node_guard, node_reject,
                    node_vision, reset_state)
from .types import EntryPacket, IngressRequest


def build_graph(deps: Deps):
    deps.ensure()
    g = StateGraph(IngressState)

    g.add_node("collect", partial(node_collect, deps=deps))
    g.add_node("vision", partial(node_vision, deps=deps))
    g.add_node("assemble", partial(node_assemble, deps=deps))
    g.add_node("guard", partial(node_guard, deps=deps))
    g.add_node("dedup", partial(node_dedup, deps=deps))
    g.add_node("finalize", partial(node_finalize, deps=deps))
    g.add_node("reject", partial(node_reject, deps=deps))

    g.add_edge(START, "collect")

    def after_collect(state: IngressState) -> str:
        if state.get("needs_vision") and deps.vision is not None and deps.vision.available:
            return "vision"
        return "assemble"

    def after_guard(state: IngressState) -> str:
        guard = state.get("guard")
        return "reject" if getattr(guard, "blocked", False) else "dedup"

    g.add_conditional_edges("collect", after_collect,
                            {"vision": "vision", "assemble": "assemble"})
    g.add_edge("vision", "assemble")
    g.add_edge("assemble", "guard")
    g.add_conditional_edges("guard", after_guard,
                            {"reject": "reject", "dedup": "dedup"})
    g.add_edge("dedup", "finalize")
    g.add_edge("finalize", END)
    g.add_edge("reject", END)

    return g.compile()


class EntryLayer:
    """用户输入层的门面。

        layer = EntryLayer()
        pkt = layer.run("公司拖欠工资三个月，我能直接仲裁吗")
        if pkt.blocked: print(pkt.guard["reply"])
        else: retrieve(pkt.text)
    """

    def __init__(self, deps: Deps | None = None, settings=None,
                 client=None, vision_client=None):
        if deps is not None:
            self.deps = deps.ensure()
        else:
            self.deps = build_deps(settings=settings, client=client,
                                   vision_client=vision_client)
        self.graph = build_graph(self.deps)

    # ------------------------------------------------------------------
    def run(self, request: IngressRequest | str, **kwargs) -> EntryPacket:
        if isinstance(request, str):
            request = IngressRequest(text=request, **kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                setattr(request, k, v)
        state = reset_state(request)
        out = self.graph.invoke(state)
        packet = out.get("packet")
        if packet is None:                       # 理论上不会发生，兜底不抛
            packet = _fallback_packet(request, out)
        return packet

    def trace(self, request: IngressRequest | str, **kwargs) -> dict:
        """返回原始 state，调试用（看每个节点的中间产物）。"""
        if isinstance(request, str):
            request = IngressRequest(text=request, **kwargs)
        return self.graph.invoke(reset_state(request))

    # ------------------------------------------------------------------
    def reload_guard(self) -> dict:
        return self.deps.guard.reload()

    def stats(self) -> dict:
        vc = getattr(self.deps.vision, "client", None)
        return {
            "guard": self.deps.guard.stats() if self.deps.guard else {},
            "vision": {"available": bool(self.deps.vision and self.deps.vision.available),
                       "model": vc.cfg.model if vc else ""},
            "chat": {"available": self.deps.client is not None,
                     "model": self.deps.client.cfg.model if self.deps.client else ""},
            "settings": self.deps.settings.to_public_dict(),
        }


def _fallback_packet(req: IngressRequest, state: dict) -> EntryPacket:
    guard = state.get("guard")
    return EntryPacket(
        session_id=req.session_id, turn_id=req.turn_id,
        text=state.get("text") or "",
        display_text=state.get("user_text") or "",
        guard=guard.to_dict() if guard else {},
        errors=list(state.get("errors") or []) + ["图未产出 EntryPacket，使用兜底出口"],
        elapsed_ms=int((time.perf_counter() - float(state.get("t0") or time.perf_counter())) * 1000),
        trace=list(state.get("trace") or []),
    )
