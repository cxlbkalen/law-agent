# -*- coding: utf-8 -*-
"""LangGraph 节点实现。每个节点只做一件事，只返回自己改动的字段。

节点顺序（= 数据流）：
    collect → vision → assemble → guard → dedup → finalize
                 └────────────────────────────→ reject（guard 判拦）

为什么 vision 在 guard 之前：图片里的文字也是用户输入，同样要过安全检查。
如果先拦后读图，一张写着违规内容的截图就能绕过去。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from lca_core.config import Settings, get_settings
from lca_core.llm import ChatClient
from . import normalize as nz
from .attachments import load_attachments, mark_primary
from .dedup import Deduplicator
from .guard.policy import GuardPipeline
from .types import (Attachment, DedupResult, EntryPacket, GuardResult,
                    IngressRequest, VisionResult)
from .vision import VisionAnalyzer, merge_case_hint


# --------------------------------------------------------------------- 依赖
@dataclass
class Deps:
    settings: Settings
    client: ChatClient | None = None
    guard: GuardPipeline | None = None
    dedup: Deduplicator | None = None
    vision: VisionAnalyzer | None = None
    trace: list[str] = field(default_factory=list)

    def ensure(self) -> "Deps":
        if self.guard is None:
            self.guard = GuardPipeline(self.settings, self.client)
        if self.dedup is None:
            self.dedup = Deduplicator(self.settings)
        if self.vision is None:
            self.vision = VisionAnalyzer(
                None, max_pdf_pages=self.settings.vision_max_pdf_pages)
        return self


def build_deps(settings: Settings | None = None, client: ChatClient | None = None,
               vision_client: ChatClient | None = None) -> Deps:
    """按配置装配依赖。没有模型 Key 也能起来（降级运行），方便本地调试与测试。"""
    s = settings or get_settings()
    if client is None and s.chat.usable:
        try:
            client = ChatClient(s.chat)
        except Exception:  # noqa: BLE001
            client = None
    if vision_client is None and s.vision and s.vision.usable:
        try:
            vision_client = ChatClient(s.vision)
        except Exception:  # noqa: BLE001
            vision_client = None

    vision = VisionAnalyzer(vision_client, max_pdf_pages=s.vision_max_pdf_pages)
    return Deps(
        settings=s,
        client=client,
        guard=GuardPipeline(s, client),
        dedup=Deduplicator(s),
        vision=vision,
    ).ensure()


# --------------------------------------------------------------------- 状态
class IngressState(TypedDict, total=False):
    request: IngressRequest
    t0: float
    user_text: str
    attachments: list[Attachment]
    visions: list[VisionResult]
    primary: str
    needs_vision: bool
    intra_paragraphs: int
    intra_attachments: int
    intra_chars: int
    text: str
    content_mode: str
    questions: list[str]
    case_hint: dict
    guard: GuardResult
    dedup: DedupResult
    packet: EntryPacket
    errors: list[str]
    trace: list[str]


def _err(state: IngressState, msg: str) -> list[str]:
    return list(state.get("errors") or []) + [msg]


# --------------------------------------------------------------------- 节点
def node_collect(state: IngressState, deps: Deps) -> dict:
    """接入：附件抽取 + 段落级去重 + 判定主体信息。"""
    req: IngressRequest = state["request"]
    trace = list(state.get("trace") or [])
    errors: list[str] = []

    user_text = nz.clean_text(req.text)
    user_text, dropped = nz.dedup_paragraphs(user_text)
    if dropped:
        trace.append(f"用户文字内折叠重复段落 {dropped} 段")

    atts, att_errors = load_attachments(
        req.attachments,
        max_count=deps.settings.max_attachments,
        max_mb=deps.settings.max_attachment_mb,
        vision_max_mb=deps.settings.vision_max_image_mb,
    )
    errors.extend(att_errors)

    intra_chars = 0
    for a in atts:
        if a.kind in ("docx", "pdf", "text") and a.text:
            cleaned, d = nz.dedup_paragraphs(nz.clean_text(a.text))
            if d:
                intra_chars += d
                trace.append(f"{a.name}：折叠重复段落 {d} 段")
            a.text = cleaned
            a.n_chars = len(cleaned)

    if not user_text and not any(a.status == "ok" for a in atts):
        errors.append("没有可处理的内容（文字为空且附件均不可用）")

    primary = mark_primary(atts, len(user_text))
    needs_vision = any(
        (a.status == "ok" and a.kind == "image") or
        (a.status == "ok" and a.kind == "pdf" and a.needs_ocr and not a.text.strip())
        for a in atts)
    if needs_vision and not (deps.vision and deps.vision.available):
        errors.append("输入含图片/扫描件，但未配置视觉模型（VISION_MODEL），"
                      "图片内容未纳入正文")

    trace.append(
        f"接入完成：文字 {len(user_text)} 字，附件 {len([a for a in atts if a.status == 'ok'])} 个，"
        f"主体={primary}，需视觉={needs_vision}")
    for a in atts:
        trace.append(f"  · {a.name}｜{a.kind}｜{a.status}｜{a.n_chars}字"
                     + (f"｜{a.note}" if a.note else ""))

    return {"user_text": user_text, "attachments": atts, "primary": primary,
            "needs_vision": needs_vision, "intra_paragraphs": dropped,
            "intra_attachments": len([a for a in atts if a.status == "duplicate"]),
            "intra_chars": intra_chars, "errors": errors, "trace": trace}


def node_vision(state: IngressState, deps: Deps) -> dict:
    """图像理解：事实转写 + 意图识别。失败不阻断，写错误继续走。"""
    trace = list(state.get("trace") or [])
    errors = list(state.get("errors") or [])
    atts: list[Attachment] = list(state.get("attachments") or [])
    user_text = state.get("user_text") or ""
    analyzer: VisionAnalyzer = deps.vision

    visions: list[VisionResult] = []
    for a in atts:
        need = (a.kind == "image" and a.status == "ok") or \
               (a.kind == "pdf" and a.status == "ok" and a.needs_ocr and not a.text.strip())
        if not need:
            continue
        v = analyzer.analyze(a, hint=user_text[:300])
        visions.append(v)
        if v.ok:
            trace.append(f"视觉理解 {a.name}：{v.kind}，转写 {len(v.transcript)} 字，"
                         f"意图「{v.intent or '-'}」")
        else:
            errors.append(f"{a.name} 图像理解失败：{v.error}")
            trace.append(f"视觉理解 {a.name} 失败：{v.error}")

    if not visions:
        return {"visions": [], "trace": trace}

    case_hint = merge_case_hint(visions)
    return {"visions": visions, "case_hint": case_hint, "errors": errors, "trace": trace}


def node_assemble(state: IngressState, deps: Deps) -> dict:
    """拼装：所有来源 → 一份保真纯文本；顺带抽出用户的问题。"""
    trace = list(state.get("trace") or [])
    user_text = state.get("user_text") or ""
    atts: list[Attachment] = list(state.get("attachments") or [])
    visions: list[VisionResult] = list(state.get("visions") or [])
    case_hint = state.get("case_hint") or {}

    # 视觉结果要和它的附件对上号
    pairs: list[tuple[Attachment, VisionResult]] = []
    queue = list(visions)
    for a in atts:
        if not queue:
            break
        if (a.kind == "image" and a.status == "ok") or (a.kind == "pdf" and a.needs_ocr and not a.text.strip()):
            pairs.append((a, queue.pop(0)))

    text = nz.assemble(user_text, atts, pairs, case_hint if case_hint else None)
    mode = nz.content_mode(user_text, atts, state.get("primary") or "text")

    qs = nz.split_questions(user_text or text)
    extra = [q for q in (case_hint.get("questions") or []) if q not in qs]
    questions = (qs + extra)[:8]

    trace.append(f"归一化完成：{len(text)} 字，模态 {mode}，问题 {len(questions)} 条")
    return {"text": text, "content_mode": mode, "questions": questions, "trace": trace}


def node_guard(state: IngressState, deps: Deps) -> dict:
    guard = deps.guard or GuardPipeline(deps.settings, deps.client)
    # focus_text：用户自己打的字才是意图所在；附件正文只按信号抽审
    result = guard.check(state.get("text") or "",
                         focus_text=state.get("user_text") or "")
    trace = list(state.get("trace") or []) + result.trace
    return {"guard": result, "trace": trace}


def node_dedup(state: IngressState, deps: Deps) -> dict:
    req: IngressRequest = state["request"]
    d = (deps.dedup or Deduplicator(deps.settings)).check(
        req.session_id, req.turn_id, state.get("text") or "",
        intra_paragraphs=state.get("intra_paragraphs") or 0,
        intra_attachments=state.get("intra_attachments") or 0)
    trace = list(state.get("trace") or []) + d.trace
    return {"dedup": d, "trace": trace}


def node_finalize(state: IngressState, deps: Deps) -> dict:
    packet = _build_packet(state, deps, blocked=False)
    # 只有"真的进入了业务流"的输入才记忆：被拦的不记，重复问的不重复记
    if not packet.blocked and packet.dedup.get("status") in ("new", "refinement"):
        try:
            deps.dedup.remember(state["request"].session_id, state["request"].turn_id,
                                packet.text, packet.content_mode)
        except Exception:  # noqa: BLE001
            pass
    return {"packet": packet}


def node_reject(state: IngressState, deps: Deps) -> dict:
    packet = _build_packet(state, deps, blocked=True)
    return {"packet": packet}


# --------------------------------------------------------------------- 组装出口
def _build_packet(state: IngressState, deps: Deps, blocked: bool) -> EntryPacket:
    req: IngressRequest = state["request"]
    atts: list[Attachment] = list(state.get("attachments") or [])
    visions: list[VisionResult] = list(state.get("visions") or [])
    guard: GuardResult = state.get("guard") or GuardResult()
    dedup: DedupResult = state.get("dedup") or DedupResult()
    case_hint = dict(state.get("case_hint") or {})
    blocked = blocked or bool(guard.blocked)
    text = "" if blocked else (state.get("text") or "")

    flags: dict[str, Any] = {
        "needs_vision": bool(state.get("needs_vision")),
        "vision_ok": all(v.ok for v in visions) if visions else None,
        "is_scene_image": any(v.kind == "scene_photo" for v in visions),
        "crisis": guard.crisis,
        "review": (not blocked) and bool(guard.reply),
        "guard_degraded": guard.degraded,
        "guard_mode": guard.mode,
        "guard_coverage": guard.coverage,
        "off_topic": guard.off_topic,
        "off_topic_category": guard.category,
        "attachment_error": any(a.status == "error" for a in atts),
        "empty": not text.strip(),
    }
    if guard.crisis:
        from .guard.replies import REPLY_CRISIS
        flags["crisis_reply"] = REPLY_CRISIS

    return EntryPacket(
        session_id=req.session_id,
        turn_id=req.turn_id,
        content_mode=state.get("content_mode") or "text",
        text=text,
        display_text=(state.get("user_text") or "").strip(),
        questions=list(state.get("questions") or []),
        case_hint=case_hint,
        attachments=[a.to_dict() for a in atts],
        guard=guard.to_dict(),
        dedup=dedup.to_dict(),
        flags=flags,
        errors=list(state.get("errors") or []),
        elapsed_ms=int((time.perf_counter() - float(state.get("t0") or time.perf_counter())) * 1000),
        trace=list(state.get("trace") or []),
    )


def reset_state(req: IngressRequest) -> IngressState:
    return {"request": req, "t0": time.perf_counter(), "trace": [], "errors": []}
