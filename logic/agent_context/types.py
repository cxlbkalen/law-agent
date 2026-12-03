# -*- coding: utf-8 -*-
"""上下文层的数据契约。

三层东西容易混，先分清楚：
    Message       发给模型的一条消息（OpenAI 格式，含 tool_calls / tool 角色）
    TurnRecord    一轮对话的完整存档（问题 + RAG 原文 + 回答 + 工具记录 + 该轮消息）
    ContextStats  这一次组装出来的上下文长什么样（给排障和成本看）
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any

Message = dict[str, Any]


# --------------------------------------------------------------------- 输入
@dataclass
class TurnInput:
    """一次提问。question 来自 user_input 层处理后的纯文本（EntryPacket.text）。

    extra 是给编排层用的：plan-and-execute 会把各子任务的分析结果放在这里，
    作为"本轮已有素材"拼进当前轮，而不是塞进 question 污染会话记忆。
    """

    question: str
    session_id: str = "default"
    rag_text: str = ""                 # 本轮知识库召回，已拼好的纯文本
    extra: str = ""                    # 本轮附加素材（子任务结果等）
    turn_id: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.turn_id:
            self.turn_id = "c_" + uuid.uuid4().hex[:12]


# --------------------------------------------------------------------- 工具
@dataclass
class ToolCallRecord:
    call_id: str
    name: str
    arguments: dict = field(default_factory=dict)
    ok: bool = False
    result: str = ""
    error: str = ""
    elapsed_ms: int = 0
    source: str = "local"              # local / mcp
    round: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ToolCallRecord":
        return ToolCallRecord(
            call_id=d.get("call_id", ""), name=d.get("name", ""),
            arguments=d.get("arguments") or {}, ok=bool(d.get("ok")),
            result=d.get("result", ""), error=d.get("error", ""),
            elapsed_ms=int(d.get("elapsed_ms") or 0),
            source=d.get("source", "local"), round=int(d.get("round") or 0))

    def brief(self) -> str:
        flag = "ok" if self.ok else "err"
        return f"{self.name}({flag},{self.elapsed_ms}ms)"

    @property
    def content(self) -> str:
        """回灌给模型的文本。失败时给可读错误，让模型自己决定重试还是换路子。"""
        return self.result if self.ok else f"[工具执行失败] {self.error}"


# --------------------------------------------------------------------- 存档
@dataclass
class TurnRecord:
    turn_id: str
    session_id: str
    index: int
    ts: float
    question: str
    answer: str
    rag_text: str = ""
    messages: list[Message] = field(default_factory=list)   # 本轮产生的消息（不含 system/摘要）
    tool_calls: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    system_hash: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "TurnRecord":
        return TurnRecord(
            turn_id=d.get("turn_id", ""), session_id=d.get("session_id", ""),
            index=int(d.get("index") or 0), ts=float(d.get("ts") or 0),
            question=d.get("question", ""), answer=d.get("answer", ""),
            rag_text=d.get("rag_text", ""),
            messages=list(d.get("messages") or []),
            tool_calls=list(d.get("tool_calls") or []),
            flags=list(d.get("flags") or []),
            usage=d.get("usage") or {},
            system_hash=d.get("system_hash", ""))

    def digest(self, chars: int = 160) -> str:
        """给摘要模型看的紧凑形态：问题 + 回答要点 + 用过的工具。"""
        q = (self.question or "").replace("\n", " ")[:chars]
        a = (self.answer or "").replace("\n", " ")[:chars]
        tools = "、".join(t.get("name", "") for t in self.tool_calls if isinstance(t, dict))
        line = f"[第{self.index}轮] 问：{q}\n答：{a}"
        if tools:
            line += f"\n工具：{tools}"
        return line


# --------------------------------------------------------------------- 统计
@dataclass
class ContextStats:
    total_turns: int = 0               # 会话总轮数（含已压缩的）
    window_turns: int = 0              # 本轮窗口内完整保留的轮数
    summarized_turns: int = 0          # 被压进摘要的轮数
    summary_segments: int = 0          # 注入了几段摘要（每段一个 summary_id）
    summary_chars: int = 0
    system_chars: int = 0
    message_chars: int = 0
    rag_chars: int = 0
    replay_messages: int = 0           # 历史轮次回放出来的消息条数
    replay_tool_calls: int = 0         # 历史轮次里被回放的工具调用次数
    tool_rounds: int = 0
    tool_calls: int = 0
    est_tokens: int = 0                # 粗估：中文约 1.6 字符/token，真实用量看 TurnRecord.usage
    rag_truncated: bool = False
    system_hash: str = ""
    summary_updated: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def brief(self) -> str:
        seg = f"｜摘要 {self.summary_segments} 段" if self.summary_segments else ""
        return (f"轮次 {self.window_turns}/{self.total_turns}（摘要 {self.summarized_turns}）"
                f"｜{self.message_chars}字≈{self.est_tokens}tok"
                f"｜工具 {self.tool_calls} 次{seg}")


# --------------------------------------------------------------------- 输出
@dataclass
class TurnOutput:
    turn_id: str
    answer: str
    messages: list[Message] = field(default_factory=list)
    tool_records: list[ToolCallRecord] = field(default_factory=list)
    stats: ContextStats = field(default_factory=ContextStats)
    flags: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)   # 本轮真实 token（编排层做预算熔断用）
    raw: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.answer)

    def to_dict(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "answer": self.answer,
            "messages": self.messages,
            "tool_records": [r.to_dict() for r in self.tool_records],
            "stats": self.stats.to_dict(),
            "flags": self.flags,
            "usage": self.usage,
        }


def now_ts() -> float:
    return time.time()
