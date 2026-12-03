# -*- coding: utf-8 -*-
"""编排层：plan-and-execute，把各环节接成一条能跑通的链路。

    from orchestration import LegalAgent

    out = LegalAgent().run("公司拖欠我三个月工资，能仲裁吗", session_id="u1")
    print(out.answer)
    print([t.goal for t in out.unfinished])      # 没做完的要如实告知

层内结构：
    types.py     Task / TaskResult / VerifyReport / FlowStats / FlowOutput
    prompts.py   提示词读取（plan.md / verify.md / synthesize.md）
    planner.py   规划与校验（两次结构化模型调用，带兜底）
    nodes.py     图节点：intake / plan / dispatch / execute / verify / revise / finalize / reject
    graph.py     StateGraph 装配 + LegalAgent 门面
    demo.py      离线演示（脚本化假模型 + 假检索）
    cli.py       python -m orchestration
"""

from .graph import LegalAgent, build_graph
from .nodes import AgentState, Deps, build_deps, reset_state
from .planner import Planner
from .types import (FlowOutput, FlowStats, Task, TaskResult, VerifyReport)

__all__ = [
    "LegalAgent", "build_graph", "Deps", "build_deps", "AgentState", "reset_state",
    "Planner", "Task", "TaskResult", "VerifyReport", "FlowStats", "FlowOutput",
]
