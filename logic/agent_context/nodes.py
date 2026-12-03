# -*- coding: utf-8 -*-
"""上下文层的 LangGraph 节点。

    prepare ─ llm ─(要工具)─ tools ─┐
                │                  └→ llm（把工具结果带回去再想一次）
                ├─(工具轮数用尽)─ wrap_up ─→ llm（不带工具，逼它收口）
                └─(有答案)────────────────→ finalize

每个节点只改自己负责的字段，错误一律记进 errors/flags，不往外抛
（除了真没模型可用——那属于装配错误，由门面在 run 时明确返回降级结果）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TypedDict

from lca_core.config import Settings, get_settings
from lca_core.llm import ChatClient, LLMError
from lca_core.trace import event, span

from .context import ContextBuilder, PromptBook
from .memory import MemoryStore
from .tools import ToolBox
from .types import (ContextStats, Message, ToolCallRecord, TurnInput, TurnOutput,
                    TurnRecord, now_ts)


# --------------------------------------------------------------------- 依赖
@dataclass
class Deps:
    settings: Settings
    client: ChatClient | None = None
    store: MemoryStore | None = None
    prompts: PromptBook | None = None
    builder: ContextBuilder | None = None
    toolbox: ToolBox | None = None

    def ensure(self) -> "Deps":
        if self.store is None:
            self.store = MemoryStore(self.settings.memory_dir)
        if self.prompts is None:
            self.prompts = PromptBook()
        if self.toolbox is None:
            self.toolbox = ToolBox(result_chars=self.settings.context_tool_result_chars)
        if self.builder is None:
            self.builder = ContextBuilder(self.settings, store=self.store,
                                          client=self.client, prompts=self.prompts)
        return self


def build_deps(settings: Settings | None = None, client: ChatClient | None = None,
               toolbox: ToolBox | None = None, store: MemoryStore | None = None,
               prompts: PromptBook | None = None) -> Deps:
    s = settings or get_settings()
    if client is None and s.chat.usable:
        try:
            client = ChatClient(s.chat)
        except Exception:  # noqa: BLE001
            client = None
    if toolbox is None:
        toolbox = ToolBox(result_chars=s.context_tool_result_chars)
    return Deps(settings=s, client=client, store=store, prompts=prompts,
                toolbox=toolbox).ensure()


# --------------------------------------------------------------------- 状态
class CtxState(TypedDict, total=False):
    turn: TurnInput
    t0: float
    messages: list[Message]
    built: object                    # BuiltContext
    stats: ContextStats
    tool_records: list[ToolCallRecord]
    rounds: int
    wrap_ups: int
    force_final: bool
    answer: str
    usage: dict
    flags: list[str]
    errors: list[str]
    trace: list[str]
    output: TurnOutput


def reset_state(turn: TurnInput) -> CtxState:
    return {"turn": turn, "t0": time.perf_counter(), "tool_records": [], "rounds": 0,
            "wrap_ups": 0, "force_final": False, "flags": list(turn.meta.get("flags") or []),
            "errors": [], "trace": [], "usage": {}}


def _strip_private(messages: list[Message]) -> list[Message]:
    """存档前去掉下划线私有字段（推理过程、usage、finish 原因）。

    推理过程是模型的草稿，留着会让记忆文件翻倍，也不会再回传给端点；
    需要复盘时看 usage 与回答即可。
    """
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


# --------------------------------------------------------------------- 节点
def node_prepare(state: CtxState, deps: Deps) -> dict:
    """压缩 + 组装：系统提示词 → 摘要 → 最近 N 轮 → 本轮提问与 RAG 原文。"""
    turn: TurnInput = state["turn"]
    with span("build", "agent_context", session=turn.session_id) as sp:
        built = deps.builder.build(turn)
        sp.set(window=built.stats.window_turns, summarized=built.stats.summarized_turns,
               summary_chars=built.stats.summary_chars,
               system_chars=built.stats.system_chars,
               system_hash=built.stats.system_hash,
               rag_chars=built.stats.rag_chars,
               msg_chars=built.stats.message_chars,
               est_tokens=built.stats.est_tokens)
        if built.flags:
            sp.set(flags=list(built.flags))
    trace = list(state.get("trace") or [])
    trace.append(f"上下文就绪：{built.stats.brief()}"
                 f"｜系统提示词 {built.stats.system_chars} 字（hash {built.stats.system_hash}）")
    trace.append(f"回放最近 {built.stats.window_turns} 轮完整对话："
                 f"{built.stats.replay_messages} 条消息、"
                 f"工具调用 {built.stats.replay_tool_calls} 次")
    if built.summary:
        ids = "、".join(str(s.get("summary_id")) for s in built.summaries)
        trace.append(f"注入历史摘要 {len(built.summary)} 字"
                     f"（{built.stats.summary_segments} 段，覆盖到第 "
                     f"{deps.store.load_summary(turn.session_id).get('through_index')} 轮；"
                     f"摘要 id：{ids}）")
    for f in built.flags:
        trace.append(f"标记：{f}")
    flags = list(state.get("flags") or []) + list(built.flags)
    return {"messages": built.messages, "built": built, "stats": built.stats,
            "flags": flags, "trace": trace}


def node_llm(state: CtxState, deps: Deps) -> dict:
    """把上下文送给大模型。带工具；本轮已用完工具轮数时强制不带。"""
    messages: list[Message] = list(state.get("messages") or [])
    trace = list(state.get("trace") or [])
    errors = list(state.get("errors") or [])
    flags = list(state.get("flags") or [])

    if deps.client is None:
        errors.append("未配置可用的大模型（chat 配置不完整），本轮无法生成回答")
        event("llm_unavailable", "llm", status="error", reason="未配置可用的大模型")
        return {"answer": "", "errors": errors,
                "flags": flags + ["llm_unavailable"], "trace": trace}

    force = bool(state.get("force_final")) or bool(
        (state["turn"].meta or {}).get("no_tools"))
    schemas = [] if force else deps.toolbox.schemas()
    trace.append("调用模型" + (f"，工具 {len(schemas)} 个" if schemas else "（不带工具）"))

    try:
        # 路由级 token 上限：精确条文题不该跟完整案情题共享 6144 的大预算。
        # 思考模型的推理 token 也在这条预算里，所以不能压得太低；
        # 这里只给"明确知道答案很短"的快路径用。
        limit = int((state["turn"].meta or {}).get("max_tokens") or 0)
        sink = (state["turn"].meta or {}).get("stream_sink")
        msg = deps.client.complete(messages, tools=schemas or None,
                                   temperature=deps.settings.chat.temperature,
                                   max_tokens=(limit or None), json_mode=False,
                                   stream_sink=(sink if callable(sink) else None))
    except LLMError as e:
        errors.append(f"模型调用失败：{e}")
        trace.append(f"模型调用失败：{e}")
        return {"answer": "", "errors": errors, "flags": flags + ["llm_error"],
                "trace": trace}

    messages.append(msg)
    calls = msg.get("tool_calls") or []
    answer = "" if calls else (msg.get("content") or "")
    usage = dict(state.get("usage") or {})
    for k, v in (msg.get("_usage") or {}).items():
        if isinstance(v, int):
            usage[k] = int(usage.get(k) or 0) + v
    if msg.get("_finish") == "length" and not calls:
        flags.append("answer_truncated")       # 预算被推理吃光或正文太长，回答可能不完整
    if calls:
        trace.append("模型请求工具：" + "、".join(
            str((c.get("function") or {}).get("name")) for c in calls))
    else:
        reasoning_chars = len(msg.get("_reasoning") or "")
        trace.append(f"模型给出回答 {len(answer)} 字（推理 {reasoning_chars} 字，"
                     f"finish={msg.get('_finish') or '-'}）")
    return {"messages": messages, "answer": answer, "usage": usage,
            "errors": errors, "flags": flags, "trace": trace}


def node_tools(state: CtxState, deps: Deps) -> dict:
    """执行工具调用，把结果以 role=tool 拼进本轮上下文。"""
    messages: list[Message] = list(state.get("messages") or [])
    records: list[ToolCallRecord] = list(state.get("tool_records") or [])
    rounds = int(state.get("rounds") or 0) + 1
    trace = list(state.get("trace") or [])
    flags = list(state.get("flags") or [])

    last = messages[-1] if messages else {}
    calls = last.get("tool_calls") or []
    for call in calls:
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        with span("invoke", "tool", tool=name, round=rounds,
                  args=fn.get("arguments") or "") as sp:
            rec = deps.toolbox.invoke(name, fn.get("arguments"), round_no=rounds)
            sp.set(ok=rec.ok, ms=rec.elapsed_ms, result_chars=len(rec.content))
            if not rec.ok:
                sp.fail(rec.error or "工具执行失败")
        rec.call_id = call.get("id") or rec.call_id
        records.append(rec)
        messages.append({"role": "tool", "tool_call_id": rec.call_id,
                         "name": name, "content": rec.content})
        trace.append(f"工具 {name} {rec.brief()}"
                     + (f"｜{rec.error}" if rec.error else ""))
        if not rec.ok:
            flags.append(f"tool_error:{name}")
    return {"messages": messages, "tool_records": records, "rounds": rounds,
            "flags": flags, "trace": trace}


def node_wrap_up(state: CtxState, deps: Deps) -> dict:
    """工具轮数用尽：明确告知模型只能用手上信息作答，再要一次不带工具的答案。"""
    messages: list[Message] = list(state.get("messages") or [])
    messages.append({"role": "user", "content":
                     "（系统提示）本轮外部工具调用次数已达上限，请不要再请求调用工具，"
                     "直接基于上述已知信息与知识库召回内容作答；"
                     "信息不足之处如实说明需要用户补充，不要编造。"})
    flags = list(state.get("flags") or []) + ["tool_rounds_exhausted"]
    trace = list(state.get("trace") or [])
    trace.append(f"工具轮数用尽（{state.get('rounds')} 轮），要求模型直接作答")
    return {"messages": messages, "force_final": True, "wrap_ups": int(state.get("wrap_ups") or 0) + 1,
            "flags": flags, "trace": trace}


def node_finalize(state: CtxState, deps: Deps) -> dict:
    """收口：存档本轮（原文进长期记忆），产出 TurnOutput。"""
    turn: TurnInput = state["turn"]
    built = state.get("built")
    records: list[ToolCallRecord] = list(state.get("tool_records") or [])
    flags = list(state.get("flags") or [])
    errors = list(state.get("errors") or [])
    answer = state.get("answer") or ""
    messages: list[Message] = list(state.get("messages") or [])

    if not answer:
        flags.append("empty_answer")
    if errors:
        flags.extend(f"error:{e.split('：')[0]}" for e in errors[:3])

    stats: ContextStats = state.get("stats") or ContextStats()
    stats.tool_rounds = int(state.get("rounds") or 0)
    stats.tool_calls = len(records)
    stats.notes = list(dict.fromkeys(list(stats.notes) + flags))

    turn_msgs = _strip_private(messages[built.turn_msg_start:]) if built is not None else []
    usage = dict(state.get("usage") or {})
    usage.update({"est_tokens": stats.est_tokens, "message_chars": stats.message_chars})
    rec = TurnRecord(
        turn_id=turn.turn_id, session_id=turn.session_id,
        index=int(getattr(built, "index", 1) or 1), ts=now_ts(),
        question=turn.question, answer=answer, rag_text=turn.rag_text or "",
        messages=turn_msgs,
        tool_calls=[r.to_dict() for r in records],
        flags=list(dict.fromkeys(flags)),
        usage=usage,
        system_hash=stats.system_hash,
    )
    stored = False
    remember = turn.meta.get("remember", True) is not False
    with span("archive", "memory", index=rec.index, remember=remember) as sp:
        if not remember:
            # 子任务执行不写记忆：一轮用户提问只该留一条存档，否则滚动摘要会被拆碎
            flags.append("not_remembered")
            sp.skip("子任务不写记忆")
        else:
            try:
                stored = deps.store.append_turn(rec)
                sp.set(stored=stored, answer_chars=len(answer),
                       tool_calls=len(records))
            except Exception as e:  # noqa: BLE001  存档失败不能吃掉这一轮的回答
                errors.append(f"长期记忆写入失败：{type(e).__name__}: {e}")
                flags.append("memory_write_failed")
                sp.fail(f"{type(e).__name__}: {e}")

    out = TurnOutput(turn_id=turn.turn_id, answer=answer, messages=messages,
                     tool_records=records, stats=stats,
                     flags=list(dict.fromkeys(flags)), usage=usage, raw={})
    trace = list(state.get("trace") or [])
    if not remember:
        trace.append(f"第 {rec.index} 轮未存档（编排层的子任务，由最终答复统一记录）")
    else:
        trace.append(f"已存档第 {rec.index} 轮（{'新增' if stored else '已存在，跳过'}），"
                     f"工具记录 {len(records)} 条")
    return {"output": out, "flags": flags, "errors": errors, "trace": trace}
