# -*- coding: utf-8 -*-
"""编排层的数据契约：任务 → 结果 → 校验 → 整轮出口。

为什么任务要带 `needs_rag`：plan-and-execute 最常见的浪费是"每个子任务都跑一遍检索"。
「梳理时间线」「让用户补材料」「解释程序流程」这些任务根本不需要法条，
硬检索不但慢，还会往上下文里灌一堆无关法条，把模型带偏。
所以"要不要检索"是**任务的属性**，不是流程的默认动作。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from lca_core.config import DEFAULT_DEBATE_TASK_TYPES

from .debate.types import DebateResult

STATUS_PENDING = "pending"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

# 任务类型：只有落在白名单里的才可能触发对抗辩论（见 lca_core.config）
TASK_TYPE_GENERAL = "general"
DEBATE_TASK_TYPES = DEFAULT_DEBATE_TASK_TYPES


# --------------------------------------------------------------------- 任务
@dataclass
class Task:
    id: str
    goal: str                       # 这一步要做什么（一句话，具体）
    needs_rag: bool = False         # ★ 只有确实需要法条时才为 True
    query: str = ""                 # 给检索系统的短语（法条名/法律概念/争点）
    done_when: str = ""             # 完成判据，必须可判定
    depends_on: list[str] = field(default_factory=list)
    kind: str = "analysis"          # analysis / retrieve / clarify / compute
    task_type: str = TASK_TYPE_GENERAL   # ★ 决定要不要走对抗辩论（白名单）
    status: str = STATUS_PENDING
    attempts: int = 0
    hint: str = ""                  # 校验器给的改进提示，重试时带进提示词

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Task":
        return Task(
            id=str(d.get("id") or ""),
            goal=str(d.get("goal") or ""),
            needs_rag=bool(d.get("needs_rag")),
            query=str(d.get("query") or ""),
            done_when=str(d.get("done_when") or ""),
            depends_on=[str(x) for x in (d.get("depends_on") or [])],
            kind=str(d.get("kind") or "analysis"),
            task_type=str(d.get("task_type") or TASK_TYPE_GENERAL),
            status=str(d.get("status") or STATUS_PENDING),
            attempts=int(d.get("attempts") or 0),
            hint=str(d.get("hint") or ""),
        )

    @property
    def finished(self) -> bool:
        return self.status in (STATUS_DONE, STATUS_SKIPPED)

    def one_line(self) -> str:
        rag = "检索" if self.needs_rag else "不检索"
        extra = "" if self.task_type == TASK_TYPE_GENERAL else f"｜{self.task_type}"
        return f"{self.id}｜{self.goal}（{rag}）{extra}"


# --------------------------------------------------------------------- 结果
@dataclass
class TaskResult:
    task_id: str
    ok: bool = False
    answer: str = ""
    round: int = 1
    rag_query: str = ""
    rag_hits: int = 0
    rag_degraded: bool = False
    rag_skipped: bool = False
    elapsed_ms: int = 0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self, chars: int = 420) -> str:
        body = (self.answer or "").strip().replace("\n", " ")
        if len(body) > chars:
            body = body[:chars] + "…"
        return body or (f"（未产出内容：{self.error}）" if self.error else "（空）")


# --------------------------------------------------------------------- 校验
@dataclass
class VerifyReport:
    all_done: bool = False
    items: list[dict] = field(default_factory=list)   # [{id, done, reason}]
    missing: list[str] = field(default_factory=list)
    hint: str = ""
    degraded: bool = False        # 校验器不可用，按"接受"处理

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def done_ids(self) -> list[str]:
        return [str(i.get("id")) for i in self.items if i.get("done")]

    def reason_of(self, task_id: str) -> str:
        for i in self.items:
            if str(i.get("id")) == task_id:
                return str(i.get("reason") or "")
        return ""


# --------------------------------------------------------------------- 统计
@dataclass
class FlowStats:
    tasks_total: int = 0
    tasks_done: int = 0
    tasks_failed: int = 0
    rounds: int = 0                 # 校验轮数（≤ max_rounds）
    rag_calls: int = 0              # 真正打到检索引擎的次数（不含缓存命中）
    rag_cached: int = 0             # 因重试复用的检索结果
    rag_hits: int = 0               # 合并去重后的法条条数
    task_llm_calls: int = 0
    tokens_used: int = 0            # 本轮真实 token（各次调用累加，用于预算熔断）
    debate_ran: bool = False        # 是否走了对抗辩论分支
    debate_degraded: bool = False
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def brief(self) -> str:
        return (f"任务 {self.tasks_done}/{self.tasks_total} 完成"
                f"｜{self.rounds} 轮校验"
                f"｜检索 {self.rag_calls} 次"
                + (f"（复用 {self.rag_cached}）" if self.rag_cached else "")
                + f"/法条 {self.rag_hits} 条"
                + ("｜辩论" + ("降级" if self.debate_degraded else "已跑")
                   if self.debate_ran else "")
                + f"｜{self.elapsed_ms} ms")


# --------------------------------------------------------------------- 出口
@dataclass
class FlowOutput:
    session_id: str
    turn_id: str
    question: str
    answer: str = ""
    trace_id: str = ""              # 全链路追踪号：拿它去 lca_core.trace 查整棵树
    blocked: bool = False
    plan: list[Task] = field(default_factory=list)
    results: list[TaskResult] = field(default_factory=list)
    verify: VerifyReport | None = None
    stats: FlowStats = field(default_factory=FlowStats)
    debate: DebateResult | None = None   # None = 本轮没走辩论（合成提示词不必感知）
    flags: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    packet: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.answer) and not self.blocked

    @property
    def unfinished(self) -> list[Task]:
        """没完成的子任务。最终答复里必须如实告知，不能装看不见。"""
        return [t for t in self.plan if t.status != STATUS_DONE]

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "trace_id": self.trace_id,
            "question": self.question,
            "answer": self.answer,
            "blocked": self.blocked,
            "plan": [t.to_dict() for t in self.plan],
            "results": [r.to_dict() for r in self.results],
            "verify": self.verify.to_dict() if self.verify else None,
            "debate": self.debate.to_dict() if self.debate else None,
            "stats": self.stats.to_dict(),
            "unfinished": [t.id for t in self.unfinished],
            "flags": self.flags,
            "errors": self.errors,
            "packet": self.packet,
        }

    def brief(self) -> str:
        mark = "已拦截" if self.blocked else ("完成" if self.ok else "无回答")
        return f"[{mark}] {self.stats.brief()}"
