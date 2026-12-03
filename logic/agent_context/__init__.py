# -*- coding: utf-8 -*-
"""Agent 上下文层：压缩 → 组装 → 送模型 → 工具回灌 → 长期记忆。

    from agent_context import AgentContextLayer, TurnInput

    layer = AgentContextLayer()
    out = layer.run(TurnInput(question="公司拖欠工资三个月能仲裁吗",
                              rag_text="《劳动争议调解仲裁法》第二十七条…",
                              session_id="u1"))
    print(out.answer, out.stats.brief())

层内结构：
    types.py     数据契约（TurnInput / ToolCallRecord / TurnRecord / ContextStats / TurnOutput）
    memory.py    长期记忆：原文 JSONL 落盘 + 关系库双写 + 永久删除
    relations.py 关系库（SQLite）：原文 turns / 分段摘要 summaries / 关联 summary_turns
    context.py   上下文组装：最近 N 轮完整回放 + 分段摘要（系统提示词永久钉在 messages[0]）
    tools.py     MCP / 本地工具 → OpenAI tools schema，执行并把结果拼回上下文
    nodes.py     LangGraph 节点
    graph.py     图装配 + AgentContextLayer 门面
    data/prompts/system.md          系统提示词（逐字不改的那个）
    data/prompts/summary.md         摘要合并指令
    data/prompts/summary_segment.md 单段摘要指令（只压这一段新对话）
"""

from .context import BuiltContext, ContextBuilder, PromptBook, dump_messages, system_hash
from .graph import AgentContextLayer, build_graph
from .memory import MemoryStore
from .nodes import Deps, build_deps
from .relations import RelationStore
from .tools import ToolBox, ToolResult
from .types import (ContextStats, ToolCallRecord, TurnInput, TurnOutput,
                    TurnRecord)

__all__ = [
    "AgentContextLayer", "build_graph", "Deps", "build_deps",
    "ContextBuilder", "BuiltContext", "PromptBook", "dump_messages", "system_hash",
    "MemoryStore", "RelationStore", "ToolBox", "ToolResult",
    "TurnInput", "TurnOutput", "TurnRecord", "ToolCallRecord", "ContextStats",
]
