# -*- coding: utf-8 -*-
"""对抗辩论子图的数据契约。

这个文件**只放数据**：不 import LLM、不读写文件、不做校验。
理由很实际——辩论这条链上最容易出错的是"字段被模型写歪"，
而只要契约是纯数据，就能用普通单测把每一种歪法钉死，不用碰模型。

三个 Agent 的产出是三种不同形状，别混：
    Claim         正方：一个立场 + 若干**必须挂 hit** 的论点
    Rebuttal      反方：只攻击、不结论，每条攻击有类型与严重度
    Adjudication  裁判：画争议地图，**没有**胜诉率字段（结构层面就不提供）

`DebateResult` 是出口：它把三份产出 + 丢弃计数 + 降级原因 + trace id 打包，
编排层只看这一个对象，不需要知道内部跑了几步。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

# --------------------------------------------------------------------- 枚举
# 攻击类型：闭集合。开放集合会让模型自己发明类型，统计与规则都失效
ATTACK_TYPES = ("要件缺失", "时效", "举证责任", "法条适用错误", "事实矛盾")
SEVERITIES = ("致命", "重大", "轻微")
CONFIDENCE_LEVELS = ("高", "中", "低")
SEVERITY_ORDER = {"致命": 0, "重大": 1, "轻微": 2}

# --------------------------------------------------------------------- 降级原因
# 触发阶段
SKIP_DISABLED = "disabled"                     # 总开关关闭
SKIP_TASK_TYPE = "task_type_not_whitelisted"   # 任务类型不在白名单
SKIP_RAG_DEGRADED = "rag_degraded"             # 检索不可用：两边都没 grounding
SKIP_FEW_HITS = "few_hits"                     # 命中不足
SKIP_BUDGET = "budget_exceeded"                # 剩余预算不足
SKIP_LATENCY = "latency_exhausted"             # 剩余时间不足（三个模型串行跑不完）
# 同一个原因在两种语境下用：触发阶段是"跳过"，执行到一半是"中止"
BUDGET_EXCEEDED = SKIP_BUDGET
# 执行阶段
ADVOCATE_FAILED = "advocate_failed"
ADVOCATE_NO_VALID_CLAIM = "advocate_no_valid_claim"
FEW_ATTACKS = "few_attacks"
TOO_MANY_DROPPED = "too_many_dropped"
JUDGE_BANNED_PHRASE = "judge_banned_phrase"
JUDGE_NO_VALID_POINT = "judge_no_valid_point"
ERROR = "error"


def is_skip_reason(reason: str) -> bool:
    """区分"根本没开始辩"和"辩了但出问题"——前者不该在答案里道歉。"""
    return reason in (SKIP_DISABLED, SKIP_TASK_TYPE, SKIP_RAG_DEGRADED,
                      SKIP_FEW_HITS, SKIP_BUDGET, SKIP_LATENCY)


# --------------------------------------------------------------------- 命中视图
@dataclass
class HitRef:
    """给辩论用的 hit 视图：带一个短 id（H1/H2…）让模型能引用。

    为什么不直接复用 retrieval.Hit：那一层没有 id，而"每个论点必须挂 hit"
    是这个子系统最核心的约束，引用必须能机器校验。短 id 也让提示词短一半。
    """

    id: str
    title: str = ""
    article: str = ""
    text: str = ""
    validity: str = ""
    score: float = 0.0

    @property
    def cite(self) -> str:
        art = (self.article or "").strip()
        return f"《{self.title}》{art}" if art else f"《{self.title}》"

    def to_prompt(self, max_chars: int = 700) -> str:
        body = (self.text or "").strip()
        if len(body) > max_chars:
            body = body[:max_chars] + "…"
        head = f"【{self.id}】{self.cite}"
        if self.validity:
            head += f"｜{self.validity}"
        return f"{head}\n{body}"

    def to_dict(self) -> dict:
        return asdict(self)


def build_hit_refs(hits) -> list[HitRef]:
    """把 retrieval.Hit 列表转成带 id 的引用视图。接受任何有 title/article 的对象。"""
    out: list[HitRef] = []
    for i, h in enumerate(hits or [], 1):
        out.append(HitRef(
            id=f"H{i}",
            title=str(getattr(h, "title", "") or ""),
            article=str(getattr(h, "article", "") or ""),
            text=str(getattr(h, "text", "") or ""),
            validity=str(getattr(h, "validity", "") or ""),
            score=float(getattr(h, "score", 0.0) or 0.0),
        ))
    return out


def render_hits(hits: list[HitRef], max_chars: int = 0) -> str:
    """给三个 Agent 共用的 hit 清单（同一份文本，减少"看到的不一样"）。"""
    if not hits:
        return "（本次没有可用法条）"
    text = "\n\n".join(h.to_prompt() for h in hits)
    if max_chars and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…（清单过长已截断）"
    return text


# --------------------------------------------------------------------- 正方
@dataclass
class Argument:
    text: str = ""
    cited_hit_id: str = ""       # ★ 必须在 HitRef 集合内，否则整条论点被丢弃
    requirement: str = ""        # 对应要件（人看的，可为空）

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Claim:
    position: str = ""
    arguments: list[Argument] = field(default_factory=list)
    confidence: float = 0.0      # 自评，仅用于观测；**不传给反方**

    @property
    def empty(self) -> bool:
        return not self.arguments

    def to_dict(self) -> dict:
        d = asdict(self)
        d["empty"] = self.empty
        return d


# --------------------------------------------------------------------- 反方
@dataclass
class Attack:
    attack_type: str = "要件缺失"
    target_argument_idx: int = 0     # 指向 Claim.arguments 的下标，必须有效
    reasoning: str = ""
    cited_hit_id: str = ""
    severity: str = "重大"
    verified: bool = False           # 由 citations 闸门填：引用是否真的可核

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rebuttal:
    attacks: list[Attack] = field(default_factory=list)

    def count(self, severity: str = "") -> int:
        if not severity:
            return len(self.attacks)
        return sum(1 for a in self.attacks if a.severity == severity)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- 裁判
@dataclass
class DisputedPoint:
    description: str = ""
    advocate_view: str = ""
    challenger_view: str = ""
    cited_hit_ids: list[str] = field(default_factory=list)
    severity: str = "重大"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Adjudication:
    agreed_facts: list[str] = field(default_factory=list)
    disputed_points: list[DisputedPoint] = field(default_factory=list)
    confidence: str = "中"           # 高 / 中 / 低
    unresolved: list[str] = field(default_factory=list)   # 无事则空

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- 出口
@dataclass
class DebateInput:
    """主图传给辩论分支的全部东西。hits 必须已经去重合并。"""

    question: str = ""
    hits: list[HitRef] = field(default_factory=list)
    context_summary: str = ""
    task_type: str = ""
    budget: dict = field(default_factory=dict)   # {limit, used, remaining}

    @property
    def remaining_budget(self) -> int:
        remaining = self.budget.get("remaining")
        if isinstance(remaining, int):
            return remaining
        limit = int(self.budget.get("limit") or 0)
        used = int(self.budget.get("used") or 0)
        return max(0, limit - used) if limit else 10 ** 9


@dataclass
class DebateResult:
    claim: Claim | None = None
    rebuttal: Rebuttal | None = None
    adjudication: Adjudication | None = None
    dropped_attacks: int = 0        # 引用不可核而被丢弃的攻击点
    dropped_arguments: int = 0      # 引用不可核而被丢弃的论点
    dropped_points: int = 0         # 引用不可核而被剔除的争议点
    degraded: bool = False
    degrade_reason: str = ""
    confidence: str = "低"           # 代码按规则算出，不采信裁判自报
    task_type: str = ""
    span_id: str = ""
    hit_map: dict = field(default_factory=dict)   # {"H1": "《劳动法》第五十条"}
    usage: dict = field(default_factory=dict)     # 三次调用的 token 合计
    elapsed_ms: int = 0

    @property
    def ok(self) -> bool:
        return (not self.degraded) and self.adjudication is not None

    @property
    def has_map(self) -> bool:
        """有没有可展示的争议地图（降级但拿到了部分结果也算）。"""
        return bool(self.adjudication and self.adjudication.disputed_points)

    def brief(self) -> str:
        if self.degrade_reason and is_skip_reason(self.degrade_reason):
            return f"未触发（{self.degrade_reason}）"
        parts = [f"置信度 {self.confidence}"]
        if self.adjudication:
            parts.append(f"争议点 {len(self.adjudication.disputed_points)}")
        if self.rebuttal:
            parts.append(f"攻击 {self.rebuttal.count()}")
        if self.dropped_attacks or self.dropped_arguments:
            parts.append(f"丢弃 论点{self.dropped_arguments}/攻击{self.dropped_attacks}")
        if self.degraded:
            parts.append(f"降级 {self.degrade_reason}")
        return "辩论：" + "｜".join(parts)

    def to_dict(self) -> dict:
        return {
            "claim": self.claim.to_dict() if self.claim else None,
            "rebuttal": self.rebuttal.to_dict() if self.rebuttal else None,
            "adjudication": self.adjudication.to_dict() if self.adjudication else None,
            "dropped_attacks": self.dropped_attacks,
            "dropped_arguments": self.dropped_arguments,
            "dropped_points": self.dropped_points,
            "degraded": self.degraded,
            "degrade_reason": self.degrade_reason,
            "confidence": self.confidence,
            "task_type": self.task_type,
            "span_id": self.span_id,
            "hit_map": self.hit_map,
            "usage": self.usage,
            "elapsed_ms": self.elapsed_ms,
            "brief": self.brief(),
        }


def skipped_result(reason: str, *, task_type: str = "") -> DebateResult:
    """没触发/没辩成时的统一出口：degraded=True，但原因是"跳过"而非"出错"。"""
    return DebateResult(degraded=True, degrade_reason=reason, confidence="低",
                        task_type=task_type)
