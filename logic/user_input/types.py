# -*- coding: utf-8 -*-
"""输入层的数据契约。

对外只暴露两个东西：
    IngressRequest  调用方交上来的原始输入（文字 + 附件路径）
    EntryPacket     输入层处理完交付给下游（检索/推理/生成）的结构

EntryPacket.text 是下游唯一需要读的字段：保真、保序、不截断的纯文本。
其余字段都是元信息，用于审计、回显、路由和可解释性。
"""
from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any


# --------------------------------------------------------------------- 输入
@dataclass
class IngressRequest:
    """一次用户输入。text 与 attachments 至少有一个非空。"""

    text: str = ""
    attachments: list[str] = field(default_factory=list)   # 本地绝对路径
    session_id: str = "default"
    turn_id: str = ""
    user_id: str = ""
    meta: dict = field(default_factory=dict)               # 渠道、业务线等透传字段

    def __post_init__(self) -> None:
        if not self.turn_id:
            self.turn_id = "t_" + uuid.uuid4().hex[:12]

    @property
    def is_empty(self) -> bool:
        return not (self.text or "").strip() and not self.attachments


# --------------------------------------------------------------------- 附件
@dataclass
class Attachment:
    """一个附件的提取结果。text 为该附件转出的纯文本（可能为空）。"""

    name: str
    path: str = ""
    kind: str = "unknown"        # text / docx / pdf / image / unsupported
    mime: str = ""
    size: int = 0
    sha256: str = ""
    text: str = ""
    n_chars: int = 0
    status: str = "ok"           # ok / error / duplicate / skipped
    note: str = ""
    is_primary: bool = False     # 是否被判定为「主体信息」
    needs_ocr: bool = False
    pages_without_text: list[int] = field(default_factory=list)
    image_bytes: bytes | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.n_chars:
            self.n_chars = len(self.text or "")

    @staticmethod
    def fingerprint(raw: bytes) -> str:
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("image_bytes", None)
        return d


# --------------------------------------------------------------------- 安全
@dataclass
class GuardHit:
    word: str
    category: str
    start: int = -1
    end: int = -1
    snippet: str = ""
    action: str = "block"        # block / review / allow
    layer: str = "hard"          # hard / soft
    why: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardVerdict:
    """软判定里模型对某一句的结论。"""

    sentence: str
    verdict: str = "allow"       # legal_consult / illegal_request / self_harm / ambiguous
    confidence: float = 0.0
    reason: str = ""
    risk_tags: list[str] = field(default_factory=list)
    action: str = "allow"        # allow / review / block
    cached: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardResult:
    blocked: bool = False
    level: str = ""              # "" / model / external / domain
    reason: str = ""
    reply: str = ""              # 直接可返给用户的话术
    mode: str = ""               # always / signals
    off_topic: bool = False      # 与法律无关（不是违规，是"不该我答"）
    category: str = ""           # off_topic 的领域名，如「编程开发」
    hits: list[GuardHit] = field(default_factory=list)          # 构成结论的条目
    signals: list[dict] = field(default_factory=list)           # 词表命中（只是提示，不等于违规）
    verdicts: list[GuardVerdict] = field(default_factory=list)   # 模型逐句结论
    risk_tags: list[str] = field(default_factory=list)
    crisis: bool = False         # 自伤/自杀风险：不拦截，但要转危机干预
    degraded: bool = False       # 判定模型不可用，按 degraded_mode 处理
    coverage: float = 1.0        # 实际送审字符占应审字符的比例
    sentences_checked: int = 0
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "level": self.level,
            "reason": self.reason,
            "reply": self.reply,
            "mode": self.mode,
            "off_topic": self.off_topic,
            "category": self.category,
            "hits": [h.to_dict() for h in self.hits],
            "signals": self.signals,
            "verdicts": [v.to_dict() for v in self.verdicts],
            "risk_tags": self.risk_tags,
            "crisis": self.crisis,
            "degraded": self.degraded,
            "coverage": self.coverage,
            "sentences_checked": self.sentences_checked,
            "trace": self.trace,
        }


# --------------------------------------------------------------------- 去重
@dataclass
class DedupResult:
    status: str = "new"          # new / duplicate / near_duplicate / refinement
    similarity: float = 0.0
    matched_turn: str = ""
    matched_snippet: str = ""
    matched_at: str = ""
    intra_paragraphs: int = 0    # 本条消息内被折叠的重复段落数
    intra_attachments: int = 0   # 因内容重复被跳过的附件数
    text: str = ""               # 去重后实际采用的文本
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("text", None)   # 正文已由 EntryPacket.text 承载，避免长文档 JSON 翻倍
        return d


# --------------------------------------------------------------------- 图片
@dataclass
class VisionResult:
    kind: str = "unknown"        # scene_photo / document_scan / screenshot / other
    transcript: str = ""         # 逐字转写（扫描件/截图用）
    scene: str = ""              # 客观事实描述
    intent: str = ""             # 用户想解决的法律问题
    legal_domain: list[str] = field(default_factory=list)
    parties: list[str] = field(default_factory=list)
    key_facts: list[str] = field(default_factory=list)
    timeline: list[dict] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    visible_risks: list[str] = field(default_factory=list)
    urgency: str = "low"
    confidence: float = 0.0
    model: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    def to_text(self, index: int = 1) -> str:
        """转成可并入正文的文本块。空字段不占位，避免留白污染下游。"""
        head = {"scene_photo": "现场/场景照片", "document_scan": "文件扫描件",
                "screenshot": "聊天/页面截图", "other": "图片"}.get(self.kind, "图片")
        lines = [f"【图片材料{index}｜{head}】"]
        if self.scene:
            lines.append(f"画面事实：{self.scene}")
        if self.transcript:
            lines.append(f"图中文字（逐字转写）：{self.transcript}")
        if self.intent:
            lines.append(f"诉求指向：{self.intent}")
        if self.key_facts:
            lines.append("关键要素：" + "；".join(self.key_facts))
        if self.timeline:
            seq = "；".join(f"{t.get('time', '?')} {t.get('event', '')}".strip()
                            for t in self.timeline if isinstance(t, dict))
            if seq:
                lines.append(f"时间线：{seq}")
        if self.parties:
            lines.append("涉及主体：" + "、".join(self.parties))
        if self.legal_domain:
            lines.append("可能涉及：" + "、".join(self.legal_domain))
        if self.visible_risks:
            lines.append("图中提示的风险点：" + "；".join(self.visible_risks))
        if self.error:
            lines.append(f"（图片解析未完成：{self.error}）")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- 出口
@dataclass
class EntryPacket:
    session_id: str
    turn_id: str
    content_mode: str = "text"       # text / document / image / mixed
    text: str = ""                   # ★ 下游只读这个
    display_text: str = ""
    questions: list[str] = field(default_factory=list)
    case_hint: dict = field(default_factory=dict)
    attachments: list[dict] = field(default_factory=list)
    guard: dict = field(default_factory=dict)
    dedup: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    trace: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    @property
    def blocked(self) -> bool:
        """被拦住、不该进入业务流。两种原因：内容违规，或与法律无关。"""
        return bool(self.guard.get("blocked"))

    @property
    def off_topic(self) -> bool:
        """是被"与法律无关"拒的，而不是被安全策略拒的。"""
        return bool(self.guard.get("off_topic"))

    @property
    def refusal(self) -> str:
        """被拦时可直接回给用户的话术（两类拒答的文案都由判定层选好）。"""
        return self.guard.get("reply") or ""

    @property
    def duplicate(self) -> bool:
        return self.dedup.get("status") in ("duplicate", "near_duplicate")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["blocked"] = self.blocked
        d["off_topic"] = self.off_topic
        d["duplicate"] = self.duplicate
        return d

    def brief(self) -> str:
        """一行摘要，便于日志与 CLI 输出。"""
        tag = ("block" if self.blocked else "pass")
        if self.off_topic:
            tag = f"off_topic:{self.guard.get('category') or '-'}"
        return (f"[{self.content_mode}] {len(self.text)}字 "
                f"guard={tag} "
                f"dedup={self.dedup.get('status', '-')} "
                f"q={len(self.questions)} err={len(self.errors)}")
