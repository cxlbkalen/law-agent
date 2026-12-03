# -*- coding: utf-8 -*-
"""上下文层的测试：不联网，模型全部用脚本化的假客户端。

重点盯四件事（也是这一层的验收标准）：
    1. 系统提示词永远在 messages[0]，且逐字不改
    2. 最近 5 轮完整、更早的进摘要、原文仍在长期记忆里
    3. 本轮提问 + 本轮 RAG 原文拼在最后一条 user 里
    4. 工具调用记录与返回结果拼回本轮上下文
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]      # .../logic/agent_context
REPO = ROOT.parent                               # .../logic
sys.path.insert(0, str(REPO))

# 测试一律离线：真实模型客户端建不出来，避免手滑烧 API
os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core.config import ModelConfig, build_settings                 # noqa: E402
from agent_context.context import PromptBook, resolve_reference, system_hash  # noqa: E402
from agent_context.graph import AgentContextLayer                 # noqa: E402
from agent_context.memory import MemoryStore                      # noqa: E402
from agent_context.tools import ToolBox                           # noqa: E402
from agent_context.types import (ToolCallRecord, TurnInput,       # noqa: E402
                                 TurnRecord)


# --------------------------------------------------------------------- 假模型
class FakeChat:
    """脚本化模型：complete 按 script 返回，chat 只用于摘要。"""

    def __init__(self, script=None, summary="合并后的摘要正文"):
        self.cfg = SimpleNamespace(model="fake-model")
        self.script = script or (lambda messages, kw: {"role": "assistant",
                                                       "content": "这是回答"})
        self.summary_text = summary
        self.calls: list[dict] = []
        self.chat_calls: list[list] = []

    def complete(self, messages, **kw):
        self.calls.append({"messages": [dict(m) for m in messages], "kw": dict(kw)})
        return self.script(messages, kw)

    def chat(self, messages, **kw):
        self.chat_calls.append([dict(m) for m in messages])
        return self.summary_text


def make_layer(tmp: str, client: FakeChat | None = None, **over) -> AgentContextLayer:
    s = build_settings()
    s.memory_dir = Path(tmp)
    s.context_keep_recent = over.get("keep", 5)
    s.context_summary_max_chars = over.get("summary_chars", 1200)
    s.context_max_rag_chars = over.get("max_rag", 0)
    s.context_tool_rounds = over.get("tool_rounds", 3)
    s.context_tool_result_chars = over.get("tool_result_chars", 6000)
    return AgentContextLayer(settings=s, client=client or FakeChat())


def seed(store: MemoryStore, session: str, n: int) -> None:
    for i in range(1, n + 1):
        store.append_turn(TurnRecord(
            turn_id=f"t{i}", session_id=session, index=i, ts=1700000000 + i,
            question=f"第{i}个问题：公司欠我{i}千工资",
            answer=f"第{i}个回答：依据《劳动法》第五十条……",
            rag_text=f"第{i}轮召回原文"))


# --------------------------------------------------------------------- 1
class TestSystemPromptPinned(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.system_text = PromptBook().system()

    def test_first_message_is_system_and_verbatim(self):
        layer = make_layer(self.tmp)
        seed(layer.deps.store, "s1", 9)
        built = layer.build_context(TurnInput(question="再问一句", session_id="s1"))
        first = built.messages[0]
        self.assertEqual(first["role"], "system")
        self.assertTrue(first["content"].startswith(self.system_text),
                        "系统提示词必须逐字出现在第一条消息开头")
        self.assertEqual(built.stats.system_hash, system_hash(self.system_text))
        # 全文里引用的关键约束不能丢
        for must in ("免责提示", "禁止行为清单", "RAG使用规则"):
            self.assertIn(must, first["content"])

    def test_system_prompt_survives_long_session(self):
        layer = make_layer(self.tmp, keep=2)
        seed(layer.deps.store, "s2", 30)
        built = layer.build_context(TurnInput(question="很长的会话之后", session_id="s2",
                                             rag_text="召回" * 5000))
        sys_msg = built.messages[0]
        self.assertIn(self.system_text, sys_msg["content"])
        self.assertTrue(built.summary, "早期轮次应已压缩成摘要")
        self.assertLess(len(built.window), 3)

    def test_only_one_system_message(self):
        layer = make_layer(self.tmp)
        seed(layer.deps.store, "s3", 7)
        built = layer.build_context(TurnInput(question="q", session_id="s3"))
        roles = [m["role"] for m in built.messages]
        self.assertEqual(roles.count("system"), 1, "摘要不能另起 system，会顶掉提示词")


# --------------------------------------------------------------------- 2
class TestRollingSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_window_and_eviction(self):
        client = FakeChat()
        layer = make_layer(self.tmp, client, keep=5)
        seed(layer.deps.store, "s", 7)
        built = layer.build_context(TurnInput(question="第七轮之后再问", session_id="s"))

        self.assertEqual(built.stats.window_turns, 5)
        self.assertEqual(built.stats.summarized_turns, 2)
        self.assertTrue(built.stats.summary_updated)
        self.assertEqual(built.summary, "合并后的摘要正文")
        self.assertEqual(len(client.chat_calls), 1, "只应触发一次摘要")
        # 1 条 system + 5 轮 * 2 条 + 1 条本轮 user
        self.assertEqual(len(built.messages), 1 + 5 * 2 + 1)
        self.assertEqual(built.messages[1]["content"], "第3个问题：公司欠我3千工资")

    def test_raw_text_kept_in_long_term_memory(self):
        layer = make_layer(self.tmp, FakeChat(), keep=3)
        seed(layer.deps.store, "s", 8)
        layer.build_context(TurnInput(question="q", session_id="s"))
        turns = layer.deps.store.load_turns("s")
        self.assertEqual(len(turns), 8, "压缩只影响上下文，原文必须一条不少")
        self.assertEqual(turns[0].rag_text, "第1轮召回原文")
        summary = layer.deps.store.load_summary("s")
        self.assertEqual(summary["through_index"], 5)

    def test_no_repeat_summarize(self):
        client = FakeChat()
        layer = make_layer(self.tmp, client, keep=5)
        seed(layer.deps.store, "s", 7)
        layer.build_context(TurnInput(question="q1", session_id="s"))
        built2 = layer.build_context(TurnInput(question="q2", session_id="s"))
        self.assertEqual(len(client.chat_calls), 1, "已压缩的轮次不应重复送摘要")
        self.assertFalse(built2.stats.summary_updated)
        self.assertEqual(built2.summary, "合并后的摘要正文")

    def test_summary_failure_falls_back(self):
        class Broken(FakeChat):
            def chat(self, messages, **kw):
                raise RuntimeError("模型炸了")

        layer = make_layer(self.tmp, Broken(), keep=2)
        seed(layer.deps.store, "s", 6)
        built = layer.build_context(TurnInput(question="q", session_id="s"))
        self.assertIn("summary_fallback", built.flags)
        self.assertTrue(built.summary, "摘要失败也要有本地兜底，不能留空")
        self.assertLessEqual(len(built.summary), 1200)

    def test_below_threshold_no_summary(self):
        client = FakeChat()
        layer = make_layer(self.tmp, client, keep=5)
        seed(layer.deps.store, "s", 3)
        built = layer.build_context(TurnInput(question="q", session_id="s"))
        self.assertEqual(built.summary, "")
        self.assertEqual(client.chat_calls, [])
        self.assertEqual(len(built.messages), 1 + 3 * 2 + 1)


# --------------------------------------------------------------------- 3
class TestCurrentTurnAssembly(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_question_and_rag_appended_last(self):
        layer = make_layer(self.tmp)
        rag = "《劳动争议调解仲裁法》第二十七条：仲裁时效为一年……"
        built = layer.build_context(TurnInput(question="拖欠工资怎么仲裁", rag_text=rag))
        last = built.messages[-1]
        self.assertEqual(last["role"], "user")
        self.assertIn("拖欠工资怎么仲裁", last["content"])
        self.assertIn(rag, last["content"])
        self.assertEqual(built.stats.rag_chars, len(rag))

    def test_missing_rag_is_explicit(self):
        layer = make_layer(self.tmp)
        built = layer.build_context(TurnInput(question="这个情况判几年"))
        self.assertIn("未命中", built.messages[-1]["content"])

    def test_rag_truncation(self):
        layer = make_layer(self.tmp, max_rag=100)
        built = layer.build_context(TurnInput(question="q", rag_text="法" * 500))
        self.assertTrue(built.stats.rag_truncated)
        self.assertLessEqual(built.stats.rag_chars, 100 + 40)
        self.assertIn("已截断", built.messages[-1]["content"])


# --------------------------------------------------------------------- 4
class TestToolSplicing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _tool_script(self, final="依据检索到的法条，仲裁时效为一年。"):
        state = {"n": 0}

        def script(messages, kw):
            state["n"] += 1
            if state["n"] == 1:
                return {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "call_1", "type": "function",
                                        "function": {"name": "lookup_law",
                                                     "arguments": json.dumps(
                                                         {"keyword": "仲裁时效"},
                                                         ensure_ascii=False)}}]}
            return {"role": "assistant", "content": final}
        return script

    def test_tool_call_roundtrip(self):
        client = FakeChat(self._tool_script())
        box = ToolBox(local={"lookup_law": lambda keyword: f"查到：{keyword} 一年"})
        layer = make_layer(self.tmp, client)
        layer.deps.toolbox = box

        out = layer.run(TurnInput(question="仲裁时效多久", session_id="s"))

        self.assertEqual(out.answer, "依据检索到的法条，仲裁时效为一年。")
        self.assertEqual(len(out.tool_records), 1)
        rec = out.tool_records[0]
        self.assertTrue(rec.ok)
        self.assertEqual(rec.name, "lookup_law")
        self.assertEqual(rec.arguments, {"keyword": "仲裁时效"})
        self.assertIn("一年", rec.result)
        self.assertEqual(out.stats.tool_calls, 1)
        self.assertEqual(out.stats.tool_rounds, 1)

        # 第二次请求模型时，上下文里必须已经带上工具返回
        second = client.calls[1]["messages"]
        roles = [m["role"] for m in second]
        self.assertEqual(roles[-1], "tool", "工具结果要作为最后一条消息回灌给模型")
        tool_msg = [m for m in second if m["role"] == "tool"][0]
        self.assertEqual(tool_msg["tool_call_id"], "call_1")
        self.assertIn("一年", tool_msg["content"])
        self.assertTrue(second[0]["content"].startswith(PromptBook().system()))

        # 存档里也要有工具记录（事后追责/复盘用）
        rec_turn = layer.deps.store.load_turns("s")[0]
        self.assertEqual(rec_turn.tool_calls[0]["name"], "lookup_law")
        self.assertEqual(rec_turn.answer, out.answer)

    def test_tool_round_cap(self):
        def always_tools(messages, kw):
            if kw.get("tools") is None:      # 收口那一次不带工具
                return {"role": "assistant", "content": "只能基于已知信息作答。"}
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"id": "c", "type": "function",
                                    "function": {"name": "ping", "arguments": "{}"}}]}

        client = FakeChat(always_tools)
        layer = make_layer(self.tmp, client, tool_rounds=2)
        layer.deps.toolbox = ToolBox(local={"ping": lambda: "pong"})

        out = layer.run(TurnInput(question="一直调工具", session_id="s"))
        self.assertEqual(out.stats.tool_rounds, 2, "工具轮数必须受配置限制")
        self.assertIn("tool_rounds_exhausted", out.flags)
        self.assertEqual(out.answer, "只能基于已知信息作答。")

    def test_tool_error_is_visible_to_model(self):
        def boom(**kw):
            raise ValueError("数据库连不上")

        def script(messages, kw):
            if any(m.get("role") == "tool" for m in messages):
                return {"role": "assistant", "content": "工具不可用，我按经验说明。"}
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "q", "arguments": "{}"}}]}

        client = FakeChat(script)
        layer = make_layer(self.tmp, client)
        layer.deps.toolbox = ToolBox(local={"q": boom})

        out = layer.run(TurnInput(question="查一下", session_id="s"))
        self.assertFalse(out.tool_records[0].ok)
        self.assertIn("数据库连不上", out.tool_records[0].error)
        self.assertIn("tool_error:q", out.flags)
        tool_msg = [m for m in client.calls[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("工具执行失败", tool_msg["content"])


# --------------------------------------------------------------------- 5
class TestToolBoxSpecs(unittest.TestCase):
    def test_dict_and_object_specs(self):
        class Spec:
            name = "get_statute"
            description = "按法条名取原文"

            @staticmethod
            def to_function_schema():
                return {"name": "get_statute", "description": "按法条名取原文",
                        "parameters": {"type": "object",
                                       "properties": {"title": {"type": "string"}},
                                       "required": ["title"]}}

        class Atom:
            specs = [Spec(), {"name": "search_case", "description": "检索案例",
                              "parameters": {"type": "object", "properties": {}}}]

            def call_text(self, name, args):
                return f"{name} 返回给 {args}"

        box = ToolBox(Atom())
        names = box.names()
        self.assertEqual(set(names), {"get_statute", "search_case"})
        for s in box.schemas():
            self.assertEqual(s["type"], "function")
            self.assertIn("parameters", s["function"])
        rec = box.invoke("get_statute", {"title": "劳动法第五十条"})
        self.assertTrue(rec.ok)
        self.assertEqual(rec.source, "mcp")
        self.assertIn("get_statute", rec.result)

    def test_empty_toolbox(self):
        box = ToolBox()
        self.assertFalse(box.available)
        self.assertEqual(box.schemas(), [])
        rec = box.invoke("nope", {})
        self.assertFalse(rec.ok)
        self.assertIn("不存在", rec.error)

    def test_local_signature_schema(self):
        def add(a: int, b: int = 1) -> int:
            """两数相加"""
            return a + b

        box = ToolBox(local={"add": add})
        sc = box.schemas()[0]["function"]
        self.assertEqual(sc["parameters"]["properties"]["a"]["type"], "integer")
        self.assertEqual(sc["parameters"]["required"], ["a"])
        self.assertEqual(box.invoke("add", {"a": 2}).result, "3")

    def test_result_clipped(self):
        box = ToolBox(local={"big": lambda: "x" * 100}, result_chars=200)
        rec = box.invoke("big", {})
        self.assertLess(len(rec.result), 300)
        self.assertNotIn("已截断", rec.result)
        box2 = ToolBox(local={"big": lambda: "x" * 5000}, result_chars=200)
        self.assertIn("已截断", box2.invoke("big", {}).result)


# --------------------------------------------------------------------- 6
class TestMemoryStore(unittest.TestCase):
    def test_roundtrip_and_idempotent(self):
        tmp = tempfile.mkdtemp()
        store = MemoryStore(tmp)
        rec = TurnRecord(turn_id="t1", session_id="s", index=1, ts=1.0,
                         question="问", answer="答", rag_text="召回")
        self.assertTrue(store.append_turn(rec))
        self.assertFalse(store.append_turn(rec), "同一 turn 不应重复落盘")
        self.assertEqual(store.next_index("s"), 2)
        got = store.load_turns("s")[0]
        self.assertEqual((got.question, got.answer, got.rag_text), ("问", "答", "召回"))
        self.assertTrue((Path(tmp) / "s" / "turns.jsonl").exists())

    def test_session_isolation_and_bad_names(self):
        tmp = tempfile.mkdtemp()
        store = MemoryStore(tmp)
        for sid in ("a", "b"):
            store.append_turn(TurnRecord(turn_id=f"{sid}1", session_id=sid, index=1,
                                         ts=1.0, question=sid, answer=""))
        self.assertEqual(len(store.load_turns("a")), 1)
        self.assertEqual(len(store.load_turns("b")), 1)
        weird = MemoryStore.key("../../etc/passwd")
        self.assertNotIn("/", weird)
        self.assertNotIn("..", weird)

    def test_summary_persist(self):
        tmp = tempfile.mkdtemp()
        store = MemoryStore(tmp)
        store.save_summary("s", "摘要内容", through_index=3, turns=3)
        fresh = MemoryStore(tmp)                 # 模拟进程重启
        got = fresh.load_summary("s")
        self.assertEqual(got["text"], "摘要内容")
        self.assertEqual(got["through_index"], 3)

    def test_corrupt_line_skipped(self):
        tmp = tempfile.mkdtemp()
        store = MemoryStore(tmp)
        seed(store, "s", 2)
        with open(Path(tmp) / "s" / "turns.jsonl", "a", encoding="utf-8") as f:
            f.write("{坏行\n")
        self.assertEqual(len(MemoryStore(tmp).load_turns("s")), 2)


# --------------------------------------------------------------------- 7
class TestTypes(unittest.TestCase):
    def test_record_dict_roundtrip(self):
        rec = TurnRecord(turn_id="t", session_id="s", index=1, ts=1.0,
                         question="q", answer="a",
                         tool_calls=[ToolCallRecord("c1", "x", {"k": 1}, True, "ok").to_dict()])
        back = TurnRecord.from_dict(json.loads(json.dumps(rec.to_dict())))
        self.assertEqual(back.question, "q")
        self.assertEqual(back.tool_calls[0]["name"], "x")

    def test_turn_id_autogen(self):
        self.assertTrue(TurnInput(question="q").turn_id.startswith("c_"))

    def test_digest(self):
        rec = TurnRecord(turn_id="t", session_id="s", index=3, ts=1.0,
                         question="问题" * 200, answer="答案",
                         tool_calls=[{"name": "lookup"}])
        d = rec.digest(50)
        self.assertIn("第3轮", d)
        self.assertIn("lookup", d)
        self.assertLess(len(d), 200)


# --------------------------------------------------------------------- 8
class TestNoModelDegrade(unittest.TestCase):
    def test_run_without_client(self):
        tmp = tempfile.mkdtemp()
        s = build_settings()
        s.memory_dir = Path(tmp)
        s.chat = ModelConfig()               # 不可用 → 装配阶段就不会建客户端
        layer = AgentContextLayer(settings=s, client=None)
        self.assertIsNone(layer.deps.client)
        out = layer.run(TurnInput(question="没有模型时会怎样", session_id="s"))
        self.assertEqual(out.answer, "")
        self.assertIn("llm_unavailable", out.flags)
        self.assertFalse(out.ok)
        # 上下文仍然组装成功，便于排查
        self.assertTrue(out.messages[0]["content"].startswith(PromptBook().system()))


class ReferenceResolutionTest(unittest.TestCase):
    def test_two_previous_laws_are_resolved(self):
        history = [
            TurnRecord(turn_id="1", session_id="s", index=1, ts=1.0,
                       question="宪法第5条", answer="最终答复"),
            TurnRecord(turn_id="2", session_id="s", index=2, ts=2.0,
                       question="合同法第2条", answer="最终答复"),
        ]
        ref = resolve_reference("这两个法典的优先级", history)
        self.assertIsNotNone(ref)
        self.assertEqual(ref["names"],
                         ["中华人民共和国宪法", "中华人民共和国合同法"])
        self.assertIn("上下文指代解析", ref["block"])

    def test_explicit_law_is_not_overridden(self):
        history = [
            TurnRecord(turn_id="1", session_id="s", index=1, ts=1.0,
                       question="宪法第5条", answer="最终答复"),
            TurnRecord(turn_id="2", session_id="s", index=2, ts=2.0,
                       question="合同法第2条", answer="最终答复"),
        ]
        self.assertIsNone(resolve_reference("民法典577条怎么理解", history))


if __name__ == "__main__":
    unittest.main(verbosity=2)
