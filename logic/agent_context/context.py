# -*- coding: utf-8 -*-
"""上下文组装：系统提示词 → 分段摘要 → 最近 N 轮完整对话 → 本轮提问 + 本轮 RAG 原文。

组装结果只有三段，顺序固定
--------------------------
    [0]  system   系统提示词原文 + 长期记忆摘要（拼在正文之后，仍是同一条消息）
    [1..]         最近 5 轮的**完整**对话：用户问题、模型的工具调用、工具返回、最终答复
    [-1]  user     本轮提问 + 本轮知识库召回原文（+ 编排层给的素材）

"完整"是这一层的硬要求：上一轮调过什么工具、工具回了什么，模型必须看得到，
否则它会重复检索、或者把已经查到的结论忘掉。工具返回值按
`context_replay_tool_chars` 裁剪，避免五轮工具输出把窗口占满。

一条铁律
--------
**系统提示词永远在 messages[0]，且逐字不改。** 压缩只能动历史，不能动它。
所以摘要块不是另起一条 system 消息（部分端点只认第一条 system），而是拼在
系统提示词正文之后；系统提示词本体由 `PromptBook` 原样读出，并计算
`system_hash` 写进统计与存档，便于事后核对"当天到底用的是哪版提示词"。

分段摘要而不是一路合并
----------------------
轮数超过 keep_recent 时，挤出去的那些轮次单独压成**一段**摘要，带自己的
`summary_id`；这段摘要覆盖哪几轮、原文是哪几条 turn，都记在关系库
（`agent_context.relations`）里。段数攒多了（总字数超过 `context_summary_max_chars`）
才把**旧段**合并一次，最近一段保持原样——每压一轮就重写整段摘要的话，
事实会一轮一轮掉，而且越到后面越慢。

摘要失败（无模型/超时）时降级为本地拼摘要，并打 `summary_fallback` 标记——
宁可摘要糙一点，也不能因为摘要失败而卡住整轮对话。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from lca_core.config import Settings, get_settings
from lca_core.trace import span

from .memory import MemoryStore
from .types import ContextStats, Message, TurnInput, TurnRecord

PROMPT_DIR = Path(os.environ.get("LCA_PROMPT_DIR")
                  or (Path(__file__).resolve().parent / "data" / "prompts"))

RAG_HEAD = "【知识库召回内容（本轮检索结果原文）】"
Q_HEAD = "【用户本轮提问】"
EXTRA_HEAD = "【本轮分步分析结果（由编排层提供，可直接采信）】"
NO_RAG_HINT = ("（本轮检索未命中任何内容。若没有法条依据，请按系统提示的要求"
               "如实说明未检索到对应法律规定，不要凭印象编造法条或案号。）")
NO_Q_HINT = "（本轮没有新的文字提问，请结合上文用户已补充的信息继续作答。）"

# 当前轮里的指代词。只在没有明确法名时启用，避免覆盖用户点名的问题。
_REFERENCE_WORDS = ("这两个", "这两部", "这俩", "上述两个", "上面两个",
                    "前面两个", "前两部", "两部法典", "两个法典",
                    "前者", "后者", "它们之间", "二者")
_REFERENCE_TOPICS = ("法典", "法律", "法规", "法条", "条文", "规范", "规定")
_LAW_TOKEN_RE = re.compile(
    r"《([^》]{2,60})》|([\u4e00-\u9fa5]{1,24}(?:法|条例|规定|解释|通则))")


# --------------------------------------------------------------------- 提示词
class PromptBook:
    """提示词文件读取（按 mtime 缓存，改文件即热更新）。"""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or PROMPT_DIR)
        self._cache: dict[str, tuple[float, str]] = {}

    def _read(self, name: str) -> str:
        path = self.root / name
        if not path.exists():
            raise FileNotFoundError(f"缺少提示词文件：{path}")
        mtime = path.stat().st_mtime
        hit = self._cache.get(name)
        if hit and hit[0] == mtime:
            return hit[1]
        text = path.read_text(encoding="utf-8").strip()
        self._cache[name] = (mtime, text)
        return text

    def system(self) -> str:
        return self._read("system.md")

    def summary(self) -> str:
        return self._read("summary.md")

    def read(self, name: str) -> str:
        """按文件名读提示词（分段摘要另有自己的模板）。"""
        return self._read(name)

    def summary_segment(self) -> str:
        """把"若干轮新对话"单独压成一段时用的提示词。"""
        try:
            return self._read("summary_segment.md")
        except FileNotFoundError:
            # 缺模板不许打断主流程：退回通用摘要模板，摘要粗糙好过没有
            return self.summary()


def system_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------- 产物
@dataclass
class BuiltContext:
    """一次组装的结果。messages 直接可发给模型。"""

    messages: list[Message]
    stats: ContextStats
    system: str
    summary: str = ""
    summaries: list[dict] = field(default_factory=list)   # 分段摘要（每段带 summary_id）
    window: list[TurnRecord] = field(default_factory=list)
    index: int = 1                       # 本轮在会话中的序号
    turn_msg_start: int = 1              # 本轮新消息从 messages 的第几条开始（跳过 system）
    flags: list[str] = field(default_factory=list)

    def turn_messages(self) -> list[Message]:
        return self.messages[self.turn_msg_start:]


# --------------------------------------------------------------------- 构建器
class ContextBuilder:
    def __init__(self, settings: Settings | None = None,
                 store: MemoryStore | None = None, client=None,
                 prompts: PromptBook | None = None):
        self.settings = settings or get_settings()
        self.store = store or MemoryStore(self.settings.memory_dir)
        self.client = client                    # 只用于生成摘要
        self.prompts = prompts or PromptBook()

    # ------------------------------------------------------------------ 主入口
    def build(self, turn: TurnInput, history: list[TurnRecord] | None = None) -> BuiltContext:
        s = self.settings
        system = self.prompts.system()
        flags: list[str] = []

        # 子任务执行走 use_history=False：每个子任务都回放整段历史既贵又容易串味，
        # 编排层已经把该带的案情放进 question 里了。
        use_history = turn.meta.get("use_history", True) is not False
        if not use_history:
            turns: list[TurnRecord] = []
        elif history is not None:
            turns = list(history)
        else:
            turns = self.store.load_turns(turn.session_id)
        turns = [t for t in turns if t.turn_id != turn.turn_id]
        turns.sort(key=lambda t: t.index)
        index = (turns[-1].index if turns else 0) + 1

        keep = max(1, int(s.context_keep_recent))
        window = turns[-keep:] if len(turns) > keep else list(turns)
        evicted = turns[:-keep] if len(turns) > keep else []
        ref = resolve_reference(turn.question, window) if use_history else None
        if ref:
            flags.append(f"reference_resolved:{ref['phrase']}")

        segs, updated, sum_flags = ([], False, []) if not use_history \
            else self._memory_summary(turn.session_id, evicted)
        flags.extend(sum_flags)
        summary = _join_segments(segs)

        messages: list[Message] = [{"role": "system",
                                     "content": _with_summary(system, summary)}]
        tool_chars = int(s.context_replay_tool_chars or 1200)
        replay_msgs = replay_calls = 0
        for t in window:
            part = _replay(t, tool_chars=tool_chars)
            replay_msgs += len(part)
            replay_calls += sum(len(m.get("tool_calls") or []) for m in part)
            messages.extend(part)
        turn_start = len(messages)

        rag_text, truncated = self._clip_rag(turn.rag_text or "", flags)
        extra = _with_reference(turn.extra, ref)
        messages.append({"role": "user",
                         "content": _current_block(turn.question, rag_text, extra)})

        msg_chars = _msg_chars(messages)
        stats = ContextStats(
            total_turns=len(turns) + 1,
            window_turns=len(window),
            summarized_turns=max(0, len(evicted)),
            summary_segments=len(segs),
            summary_chars=len(summary),
            system_chars=len(system),
            message_chars=msg_chars,
            rag_chars=len(rag_text),
            replay_messages=replay_msgs,
            replay_tool_calls=replay_calls,
            est_tokens=estimate_tokens(msg_chars),
            rag_truncated=truncated,
            system_hash=system_hash(system),
            summary_updated=updated,
            notes=list(flags),
        )
        return BuiltContext(messages=messages, stats=stats, system=system,
                            summary=summary, summaries=segs, window=window,
                            index=index, turn_msg_start=turn_start, flags=flags)

    # ------------------------------------------------------------------ 摘要
    def _memory_summary(self, session_id: str, evicted: list[TurnRecord]
                        ) -> tuple[list[dict], bool, list[str]]:
        """把挤出窗口的轮次压成"一段"摘要。返回 (段列表, 是否更新, 标记)。

        一段 = 一个 summary_id + 它覆盖的若干轮。原文不动，关联记进关系库，
        所以哪天要回答"第三笔转账多少"，顺着 summary_id 就能把原文找回来。
        """
        segs = self.store.load_summaries(session_id)
        if not evicted:
            return segs, False, []

        through = max([int(x.get("to_index") or 0) for x in segs] or [0])
        pending = [t for t in evicted if t.index > through]
        if not pending:
            return segs, False, []          # 已经压过了，别重复烧 token

        flags: list[str] = []
        budget = max(200, int(self.settings.context_summary_max_chars or 1200))
        target = max(120, min(int(self.settings.context_summary_segment_chars or 500),
                              budget))
        with span("segment_summary", "memory", evicted=len(pending), target=target,
                  prior_segments=len(segs)) as sp:
            # 上一段只当背景（帮模型看懂"他/这笔钱"指谁），不让它重复已写过的内容
            hint = (segs[-1].get("text") or "") if segs else ""
            text = self.summarize_segment(hint, pending, target)
            if not text:
                text = _fallback_summary("", pending, target)
                flags.append("summary_fallback")
                sp.degrade("模型摘要不可用，用规则摘要兜底")
            seg = self.store.add_summary(session_id, text,
                                         [t.turn_id for t in pending],
                                         pending[0].index, pending[-1].index)
            sp.set(summary_id=seg.get("summary_id"), chars=len(text),
                   through=pending[-1].index)
        flags.append(f"summary_segment:{seg.get('summary_id')}")

        segs = self.store.load_summaries(session_id)
        segs, more = self._compact(session_id, segs, budget)
        return segs, True, flags + more

    def _compact(self, session_id: str, segs: list[dict], budget: int
                 ) -> tuple[list[dict], list[str]]:
        """段数攒多了：把旧段合并成一段，压回预算内。

        最近一段默认不动（它对应刚刚过去的几轮，细节最要紧）；只剩两段还超预算时
        干脆全并成一段，否则"合并旧段"这一步永远减不掉段数，每轮白烧一次调用。
        """
        total = sum(len(x.get("text") or "") for x in segs)
        if total <= budget or len(segs) < 2:
            return segs, []
        if len(segs) >= 3:
            old, keep = segs[:-1], [segs[-1]]
        else:
            old, keep = list(segs), []
        room = max(200, budget - sum(len(x.get("text") or "") for x in keep))
        flags: list[str] = []
        with span("merge_summaries", "memory", segments=len(old), room=room) as sp:
            text = self.merge_segments(old, room)
            if not text:
                text = _join_segments(old)[:room]
                flags.append("summary_merge_fallback")
                sp.degrade("合并摘要的模型不可用，用拼接兜底")
            self.store.merge_summaries(session_id, old, text)
            sp.set(chars=len(text))
        return self.store.load_summaries(session_id), flags + ["summary_merged"]

    def _call_summary(self, prompt_name: str, user: str, max_chars: int) -> str:
        """调模型写摘要；不可用或失败返回空串，由调用方降级。"""
        if self.client is None:
            return ""
        try:
            # 思考模型的推理 token 也吃预算，摘要正文的输出预算不能按字数直接给
            text = self.client.chat(
                [{"role": "system", "content": self.prompts.read(prompt_name)},
                 {"role": "user", "content": user}],
                temperature=0.0, max_tokens=max(1024, max_chars), json_mode=False)
        except Exception:  # noqa: BLE001  摘要失败不能拖垮主流程
            return ""
        text = (text or "").strip()
        if not text:
            return ""
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"
        return text

    def summarize_segment(self, prior_hint: str, turns: list[TurnRecord],
                          max_chars: int) -> str:
        """把一批新挤出去的轮次单独压成一段。"""
        if not turns:
            return ""
        blocks = "\n\n".join(t.digest(400) for t in turns)
        user = (f"前文摘要（只作背景，帮你理解指代，**不要重复它的内容**）：\n"
                f"{prior_hint or '（无）'}\n\n"
                f"本段要压缩的对话（第 {turns[0].index}-{turns[-1].index} 轮）：\n"
                f"{blocks}\n\n"
                f"请只输出这段新对话的摘要，不超过 {max_chars} 字。")
        return self._call_summary("summary_segment.md", user, max_chars)

    def merge_segments(self, segs: list[dict], max_chars: int) -> str:
        """把几段旧摘要合并成一段（合并压缩，不是简单拼接）。"""
        if not segs:
            return ""
        blocks = "\n\n".join(
            f"【第{x.get('from_index')}-{x.get('to_index')}轮】{x.get('text') or ''}"
            for x in segs)
        user = (f"以下是同一场会话里先后写下的几段摘要，需要合并成一段：\n{blocks}\n\n"
                f"请输出合并后的完整摘要，不超过 {max_chars} 字。")
        return self._call_summary("summary.md", user, max_chars)

    def summarize(self, prior: str, turns: list[TurnRecord], max_chars: int) -> str:
        """兼容入口：把若干轮并进给定摘要（老调用方还在用）。"""
        if not turns:
            return ""
        blocks = "\n\n".join(t.digest(400) for t in turns)
        user = (f"已有摘要（更早的对话，需要与新内容合并）：\n{prior or '（无）'}\n\n"
                f"需要合并进来的新对话：\n{blocks}\n\n"
                f"请输出合并后的完整摘要，不超过 {max_chars} 字。")
        return self._call_summary("summary.md", user, max_chars)

    # ------------------------------------------------------------------ 细节
    def _clip_rag(self, rag: str, flags: list[str]) -> tuple[str, bool]:
        limit = int(self.settings.context_max_rag_chars or 0)
        rag = (rag or "").strip()
        if limit <= 0 or len(rag) <= limit:
            return rag, False
        cut = len(rag) - limit
        flags.append(f"rag_truncated:{cut}")
        return rag[:limit].rstrip() + f"\n…（召回原文过长，已截断 {cut} 字）", True


# --------------------------------------------------------------------- 纯函数
def _with_summary(system: str, summary: str) -> str:
    """摘要拼在系统提示词正文之后——保证 messages[0] 仍是那条不动的 system。"""
    if not summary:
        return system
    return (f"{system}\n\n# 会话历史摘要（早于最近若干轮的对话，已压缩）\n"
            f"以下是本次会话之前的内容要点，回答时要与之保持一致；"
            f"需要核对细节时可以回看上面的原话，不要自行补全没提过的事实：\n{summary}")


def _join_segments(segs: list[dict]) -> str:
    """分段摘要拼成注入用的正文。只有一段时不加轮次标签，省 token。"""
    if not segs:
        return ""
    if len(segs) == 1:
        return (segs[0].get("text") or "").strip()
    out: list[str] = []
    for s in segs:
        text = (s.get("text") or "").strip()
        if text:
            out.append(f"【第{s.get('from_index')}-{s.get('to_index')}轮】\n{text}")
    return "\n".join(out)


# 输入层/编排层塞进来的块标题，回放时剥掉：模型该看到的是用户那句话。
_Q_HEADS = ("【用户本轮提问】", "【用户输入】")
# 本系统自己插的指令（工具轮数用尽、收口提示），不是用户说的话。
_INTERNAL_HEADS = ("（系统提示）", "(系统提示)", "【系统提示】", "[系统提示]")


def _peel(text: str) -> str:
    """剥掉块标题，并砍掉当轮的召回原文（召回原文不属于"用户说过的话"）。"""
    s = (text or "").strip()
    lines = s.splitlines()
    while lines:
        head = lines[0].strip()
        if head.startswith("【") and head.endswith("】"):
            lines.pop(0)
            continue
        break
    s = "\n".join(lines)
    cut = s.find(RAG_HEAD)
    if cut >= 0:
        s = s[:cut]
    return s.strip()


def _user_text(t: TurnRecord, fallback: str = "") -> str:
    """一轮历史里"用户问的那句话"。"""
    q = _peel(t.question or "") or _peel(fallback)
    return q


def _is_internal(text: str) -> bool:
    s = (text or "").strip()
    return any(s.startswith(h) for h in _INTERNAL_HEADS)


def _clip(text: str, limit: int, empty: str = "") -> str:
    s = (text or "").strip()
    if not s:
        return empty
    if limit <= 0 or len(s) <= limit:
        return s
    return s[:limit].rstrip() + "\n…（这条工具返回过长，回放时已截断，原文见长期记忆）"


def _slim_call(call: dict) -> Message:
    fn = call.get("function") or {}
    args = fn.get("arguments")
    return {"id": str(call.get("id") or ""),
            "type": call.get("type") or "function",
            "function": {"name": str(fn.get("name") or ""),
                         "arguments": args if isinstance(args, str)
                         else json.dumps(args or {}, ensure_ascii=False, default=str)}}


def _replay(t: TurnRecord, *, tool_chars: int = 1200) -> list[Message]:
    """把一轮历史还原成**完整**消息序列：用户问题 → 工具调用 → 工具返回 → 答复。

    为什么要连工具往返一起放回去：上一轮查过哪部法、拿到什么条文，是模型接着
    往下判断的依据。只回放问答的话，模型会重复检索、或者把已经确认的事实忘掉。
    反过来，当轮的召回原文不放——它已经被写进答复里了，重放只会把窗口撑爆。

    优先用存档里的原始消息序列（最忠实：入参、返回、真实顺序都在）；
    老存档没有消息序列时，用 question/answer/tool_calls 重建一份等价结构。
    """
    return _repair(_replay_stored(t, tool_chars) or _rebuild(t, tool_chars))


def _replay_stored(t: TurnRecord, tool_chars: int) -> list[Message]:
    msgs = [m for m in (t.messages or []) if isinstance(m, dict)]
    if not msgs:
        return []
    out: list[Message] = []
    seen_user = False
    for m in msgs:
        role = m.get("role")
        if role in (None, "system"):
            continue
        if role == "user":
            body = m.get("content")
            body = body if isinstance(body, str) else ""
            if _is_internal(body) or not body.strip():
                continue
            if not seen_user:                # 本轮第一条用户消息 = 这一轮的问句
                seen_user = True
                q = _user_text(t, body)
                if q:
                    out.append({"role": "user", "content": q})
                continue
            out.append({"role": "user", "content": body.strip()})
            continue
        if role == "assistant":
            calls = [_slim_call(c) for c in (m.get("tool_calls") or [])
                     if isinstance(c, dict)]
            body = (m.get("content") or "").strip()
            if calls:
                out.append({"role": "assistant", "content": body, "tool_calls": calls})
            elif body:
                out.append({"role": "assistant", "content": body})
            continue
        if role == "tool":
            out.append({"role": "tool",
                        "tool_call_id": str(m.get("tool_call_id") or ""),
                        "name": str(m.get("name") or ""),
                        "content": _clip(m.get("content") or "", tool_chars, "[无输出]")})
    return out


def _rebuild(t: TurnRecord, tool_chars: int) -> list[Message]:
    """没有消息序列的旧存档：用问题、工具记录、回答拼出等价结构。"""
    out: list[Message] = []
    q = _user_text(t)
    if q:
        out.append({"role": "user", "content": q})
    calls: list[Message] = []
    results: list[Message] = []
    for i, raw in enumerate(t.tool_calls or []):
        if not isinstance(raw, dict):
            continue
        cid = str(raw.get("call_id") or f"call_{t.turn_id or 't'}_{i}")
        name = str(raw.get("name") or "tool")
        calls.append({"id": cid, "type": "function",
                      "function": {"name": name,
                                   "arguments": json.dumps(raw.get("arguments") or {},
                                                           ensure_ascii=False,
                                                           default=str)}})
        body = raw.get("result") if raw.get("ok", True) \
            else f"[工具执行失败] {raw.get('error') or ''}"
        results.append({"role": "tool", "tool_call_id": cid, "name": name,
                        "content": _clip(body or "", tool_chars, "[无输出]")})
    if calls:
        out.append({"role": "assistant", "content": "", "tool_calls": calls})
        out.extend(results)
    a = (t.answer or "").strip()
    if a:
        out.append({"role": "assistant", "content": a})
    return out


def _repair(msgs: list[Message]) -> list[Message]:
    """修掉工具往返的结构问题：找不到归属的结果丢掉，欠结果的补齐。

    这两件事不做就会 400：端点要求每条 tool 消息前面必须有声明它的
    assistant.tool_calls，也要求声明过的调用必须有结果跟上。历史是"过去时"，
    中途崩过、被截断过都正常，回放时替它把结构补成合法的。
    """
    out: list[Message] = []
    pending: list[str] = []
    for m in msgs:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            if pending:
                out.extend(_pending_stubs(pending))
                pending = []
            pending = [str(c.get("id") or "") for c in m["tool_calls"]]
            out.append(m)
            continue
        if role == "tool":
            cid = str(m.get("tool_call_id") or "")
            if cid not in pending:
                continue
            pending.remove(cid)
            out.append(m)
            continue
        if pending:
            out.extend(_pending_stubs(pending))
            pending = []
        out.append(m)
    if pending:
        out.extend(_pending_stubs(pending))
    return out


def _pending_stubs(ids: list[str]) -> list[Message]:
    return [{"role": "tool", "tool_call_id": i, "name": "",
             "content": "[这次工具调用没有得到结果，本轮在此中断]"}
            for i in ids if i]


def resolve_reference(question: str,
                      history: list[TurnRecord] | None) -> dict | None:
    """解析「这两个法典」这类指代。纯规则，零模型调用。

    返回：
        {"phrase": 指代词, "names": [法名1, 法名2], "block": 注入提示}
    解析不出来返回 None。这里只做**召回候选**，最终仍由模型结合问题判断。
    """
    q = (question or "").strip()
    if not q or not any(w in q for w in _REFERENCE_WORDS):
        return None
    if not any(t in q for t in _REFERENCE_TOPICS):
        return None
    for m in _LAW_TOKEN_RE.finditer(q):
        name = (m.group(1) or m.group(2) or "").strip()
        if any(w in name for w in ("这", "那", "两个", "两部", "上述", "前面", "上面")):
            continue        # 「这两个法」是指代词，不是法名
        return None         # 用户点名具体法律，不需要猜

    names: list[str] = []
    for t in list(history or [])[-5:]:
        text = f"{t.question or ''}\n{t.answer or ''}"
        for m in _LAW_TOKEN_RE.finditer(text):
            name = (m.group(1) or m.group(2) or "").strip()
            if not name:
                continue
            if m.group(2) and not name.startswith("中华人民共和国") \
                    and name.endswith("法") \
                    and not any(w in name for w in ("省", "市", "区", "县", "自治区")):
                name = "中华人民共和国" + name
            if name not in names:
                names.append(name)
    if len(names) < 2:
        return None
    picked = names[:2]
    phrase = next(w for w in _REFERENCE_WORDS if w in q)
    block = (
        "# 上下文指代解析\n"
        f"当前问题里的「{phrase}」指最近两轮提到的："
        + "、".join(f"《{n}》" for n in picked)
        + "。请把当前问题理解为针对这两部文件的比较；"
        "若用户未给具体争议场景，先说明一般效力层级与适用规则，"
        "再提示需要场景才能给出确定结论。\n"
    )
    return {"phrase": phrase, "names": picked, "block": block}


def _with_reference(extra: str, ref: dict | None) -> str:
    if not ref:
        return extra or ""
    return (ref["block"] + ("\n" + extra.strip() if (extra or "").strip() else ""))


def _current_block(question: str, rag_text: str, extra: str = "") -> str:
    parts: list[str] = []
    q = (question or "").strip()
    parts.append(f"{Q_HEAD}\n{q}" if q else f"{Q_HEAD}\n{NO_Q_HINT}")
    parts.append(f"{RAG_HEAD}\n{rag_text}" if rag_text else f"{RAG_HEAD}\n{NO_RAG_HINT}")
    e = (extra or "").strip()
    if e:
        parts.append(f"{EXTRA_HEAD}\n{e}")
    return "\n\n".join(parts)


def estimate_tokens(chars: int) -> int:
    """中文的粗估：DeepSeek 实测约 1.6 字符/token（1080 字 → 656 token）。

    只用于显示"这个上下文大概多贵"，别拿它做硬预算判断；真实用量看 usage。
    """
    return int(chars / 1.6)


def _msg_chars(messages: list[Message]) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            n += len(c)
        elif isinstance(c, list):
            n += sum(len(str(p.get("text", ""))) for p in c if isinstance(p, dict))
        for call in (m.get("tool_calls") or []):
            fn = call.get("function") or {}
            n += len(str(fn.get("name", ""))) + len(str(fn.get("arguments", "")))
    return n


def _fallback_summary(prior: str, turns: list[TurnRecord], max_chars: int) -> str:
    """本地兜底摘要：不归纳，只保留每轮的问答骨架，尽量少丢事实。"""
    lines = [prior] if prior else []
    for t in turns:
        lines.append(t.digest(120))
    text = "\n".join(x for x in lines if x)
    if len(text) > max_chars:
        text = "…" + text[-max_chars:]
    return text


def dump_messages(messages: list[Message]) -> str:
    """调试用：把消息按角色逐条打印，长文本截断。"""
    out: list[str] = []
    for i, m in enumerate(messages):
        role = m.get("role", "?")
        body = m.get("content") or ""
        if not isinstance(body, str):
            body = json.dumps(body, ensure_ascii=False)
        body = body if len(body) <= 300 else body[:300] + f"…（共{len(body)}字）"
        out.append(f"[{i}] {role}: {body}")
        for call in (m.get("tool_calls") or []):
            fn = call.get("function") or {}
            out.append(f"      → 工具 {fn.get('name')}({fn.get('arguments')})")
    return "\n".join(out)
