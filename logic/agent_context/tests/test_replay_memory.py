# -*- coding: utf-8 -*-
"""上下文层新增契约的测试：完整轮次回放 + 分段摘要 + 摘要 id 关联原文。

盯四件事：
    1. 最近 5 轮要回放出**完整**对话：问题、工具调用、工具返回、答复
    2. 当轮的召回原文不回放（它已在答复里，重放只会撑爆窗口）
    3. 摘要分段，每段有 summary_id，能在关系库里反查到原文 turn_id
    4. 永久删除必须连关系库一起删，否则下一轮又把对话读回来

不联网：模型全部是脚本化的假客户端。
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

os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core.config import build_settings                              # noqa: E402
from agent_context.context import _peel, _repair, _replay, RAG_HEAD     # noqa: E402
from agent_context.graph import AgentContextLayer                       # noqa: E402
from agent_context.memory import MemoryStore                            # noqa: E402
from agent_context.tools import ToolBox                                 # noqa: E402
from agent_context.types import TurnInput, TurnRecord                    # noqa: E402


# --------------------------------------------------------------------- 假模型
class FakeChat:
    """脚本化模型：complete 按脚本返回，chat 固定吐一段摘要。"""

    def __init__(self, summary="摘要正文"):
        self.cfg = SimpleNamespace(model="fake-model")
        self.script = lambda messages, kw: {"role": "assistant", "content": "回答"}
        self.summary_text = summary
        self.calls: list[dict] = []
        self.chat_calls: list[list] = []

    def complete(self, messages, **kw):
        self.calls.append({"messages": [dict(m) for m in messages], "kw": dict(kw)})
        return self.script(messages, kw)

    def chat(self, messages, **kw):
        self.chat_calls.append([dict(m) for m in messages])
        if isinstance(self.summary_text, Exception):
            raise self.summary_text
        return self.summary_text


def make_layer(tmp: str, client=None, **over) -> AgentContextLayer:
    s = build_settings()
    s.memory_dir = Path(tmp)
    s.context_keep_recent = over.get("keep", 5)
    s.context_summary_max_chars = over.get("budget", 1200)
    s.context_summary_segment_chars = over.get("segment", 500)
    s.context_max_rag_chars = over.get("max_rag", 0)
    s.context_tool_rounds = over.get("tool_rounds", 3)
    s.context_tool_result_chars = over.get("tool_result_chars", 6000)
    s.context_replay_tool_chars = over.get("replay_tool_chars", 1200)
    return AgentContextLayer(settings=s, client=client or FakeChat())


def tool_turn(tid: str, idx: int, *, rag_chars: int = 0,
              tool_result: str = "《劳动法》第五十条：工资应当按月支付……") -> TurnRecord:
    """造一轮"调过工具"的完整存档，消息序列与真实运行一致。"""
    rag = (RAG_HEAD + "\n" + "法条原文" * (rag_chars // 4)) if rag_chars else ""
    user_content = f"【用户本轮提问】\n【用户输入】\n第{idx}个问题：公司欠薪\n\n{rag}"
    return TurnRecord(
        turn_id=tid, session_id="s", index=idx, ts=1700000000 + idx,
        question=f"【用户输入】\n第{idx}个问题：公司欠薪",
        answer=f"第{idx}轮答复：可以申请仲裁。",
        rag_text=rag,
        messages=[
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": f"call_{idx}", "type": "function",
                             "function": {"name": "lookup_law",
                                          "arguments": json.dumps({"kw": "工资"},
                                                                  ensure_ascii=False)}}]},
            {"role": "tool", "tool_call_id": f"call_{idx}", "name": "lookup_law",
             "content": tool_result},
            {"role": "assistant", "content": f"第{idx}轮答复：可以申请仲裁。"},
        ],
        tool_calls=[{"call_id": f"call_{idx}", "name": "lookup_law",
                     "arguments": {"kw": "工资"}, "ok": True,
                     "result": tool_result, "error": "", "elapsed_ms": 12,
                     "source": "local", "round": 1}],
    )


def plain_turn(tid: str, idx: int) -> TurnRecord:
    return TurnRecord(turn_id=tid, session_id="s", index=idx, ts=1700000000 + idx,
                      question=f"第{idx}个问题", answer=f"第{idx}轮答复")


# --------------------------------------------------------------------- 1
class TestFullReplay(unittest.TestCase):
    def test_replay_keeps_tool_roundtrip(self):
        msgs = _replay(tool_turn("t1", 1))
        roles = [m["role"] for m in msgs]
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant"])
        self.assertEqual(msgs[0]["content"], "第1个问题：公司欠薪", "只留用户那句话")
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["name"], "lookup_law")
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(msgs[2]["tool_call_id"], "call_1")
        self.assertIn("第五十条", msgs[2]["content"])
        self.assertIn("仲裁", msgs[3]["content"])

    def test_replay_drops_rag_text(self):
        """当轮召回原文不进历史回放：8000 字 ×5 轮会把窗口撑爆。"""
        rec = tool_turn("t2", 2, rag_chars=20000)
        msgs = _replay(rec)
        self.assertNotIn(RAG_HEAD, msgs[0]["content"])
        self.assertEqual(msgs[0]["content"], "第2个问题：公司欠薪")
        self.assertLess(len(msgs[0]["content"]), 40)

    def test_tool_result_clipped_on_replay(self):
        rec = tool_turn("t3", 3, tool_result="判决理由" * 1000)
        msgs = _replay(rec, tool_chars=120)
        tool_msg = [m for m in msgs if m["role"] == "tool"][0]
        self.assertLess(len(tool_msg["content"]), 250)
        self.assertIn("已截断", tool_msg["content"])

    def test_internal_prompt_not_replayed(self):
        rec = plain_turn("t4", 4)
        rec.messages = [
            {"role": "user", "content": "第4个问题"},
            {"role": "tool", "tool_call_id": "c0", "content": "x"},
            {"role": "user", "content": "（系统提示）本轮工具调用次数已达上限，请直接作答"},
            {"role": "assistant", "content": "第4轮答复"},
        ]
        msgs = _replay(rec)
        joined = "\n".join(m.get("content") or "" for m in msgs)
        self.assertNotIn("系统提示", joined)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

    def test_orphan_tool_result_dropped(self):
        """找不到归属的工具结果会让端点 400，宁可丢掉。"""
        msgs = _repair([
            {"role": "user", "content": "问"},
            {"role": "tool", "tool_call_id": "不存在", "content": "野生结果"},
            {"role": "assistant", "content": "答"},
        ])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

    def test_missing_tool_result_backfilled(self):
        """声明了调用却没有结果（中途崩过），回放时补一条占位，结构才合法。"""
        msgs = _repair([
            {"role": "user", "content": "问"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "x", "arguments": "{}"}}]},
            {"role": "user", "content": "又问"},
        ])
        roles = [m["role"] for m in msgs]
        self.assertEqual(roles, ["user", "assistant", "tool", "user"])
        self.assertEqual(msgs[2]["tool_call_id"], "c1")

    def test_legacy_record_rebuilt_from_tool_calls(self):
        """老存档只有 tool_calls、没有消息序列：照样把工具往返拼出来。"""
        rec = plain_turn("t5", 5)
        rec.tool_calls = [{"call_id": "old1", "name": "lookup_law",
                           "arguments": {"kw": "仲裁"}, "ok": True,
                           "result": "查到：一年"}]
        msgs = _replay(rec)
        self.assertEqual([m["role"] for m in msgs],
                         ["user", "assistant", "tool", "assistant"])
        self.assertEqual(msgs[2]["tool_call_id"], "old1")
        self.assertIn("一年", msgs[2]["content"])

    def test_failed_tool_call_shows_error(self):
        rec = plain_turn("t6", 6)
        rec.tool_calls = [{"call_id": "e1", "name": "q", "arguments": {}, "ok": False,
                           "result": "", "error": "数据库连不上"}]
        tool_msg = [m for m in _replay(rec) if m["role"] == "tool"][0]
        self.assertIn("数据库连不上", tool_msg["content"])

    def test_peel_strips_heads(self):
        self.assertEqual(_peel("【用户输入】\n欠薪三个月"), "欠薪三个月")
        self.assertEqual(_peel("【用户本轮提问】\n【用户输入】\n欠薪"), "欠薪")


# --------------------------------------------------------------------- 2
class TestContextAssembly(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_window_contains_full_turns(self):
        layer = make_layer(self.tmp, FakeChat(), keep=2)
        for i in (1, 2, 3):
            layer.deps.store.append_turn(tool_turn(f"t{i}", i))
        built = layer.build_context(TurnInput(question="再问一句", session_id="s"))
        roles = [m["role"] for m in built.messages]
        # system + 2 轮 ×(user,assistant,tool,assistant) + 本轮 user
        self.assertEqual(roles[0], "system")
        self.assertEqual(roles.count("tool"), 2, "两轮历史里的工具返回都要回放")
        self.assertEqual(roles.count("user"), 3)     # 2 条历史问句 + 本轮
        self.assertEqual(built.stats.replay_messages, 8)
        self.assertEqual(built.stats.replay_tool_calls, 2)
        self.assertEqual(built.stats.window_turns, 2)

    def test_summary_goes_into_system_message(self):
        layer = make_layer(self.tmp, FakeChat("租客 2024-03 起欠租 3 个月"), keep=1)
        for i in (1, 2, 3):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        built = layer.build_context(TurnInput(question="那押金呢", session_id="s"))
        self.assertEqual(built.messages[0]["role"], "system")
        self.assertIn("2024-03", built.messages[0]["content"])
        self.assertIn("会话历史摘要", built.messages[0]["content"])
        self.assertEqual(sum(1 for m in built.messages if m["role"] == "system"), 1)
        self.assertEqual(built.stats.summary_segments, 1)

    def test_end_to_end_second_turn_sees_first_tools(self):
        """真跑一轮带工具，第二轮组装时必须看得见上一轮的工具往返。"""
        def script(messages, kw):
            if any(m.get("role") == "tool" for m in messages):
                return {"role": "assistant", "content": "仲裁时效一年。"}
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "lookup_law", "arguments": "{}"}}]}

        client = FakeChat()
        client.script = script
        layer = make_layer(self.tmp, client)
        layer.deps.toolbox = ToolBox(local={"lookup_law": lambda: "查到：一年"})
        layer.run(TurnInput(question="仲裁时效多久", session_id="s"))

        client.script = lambda messages, kw: {"role": "assistant", "content": "好的"}
        out = layer.run(TurnInput(question="那工资呢", session_id="s"))
        second = client.calls[-1]["messages"]
        roles = [m["role"] for m in second]
        self.assertIn("tool", roles, "上一轮的工具返回要回到上下文里")
        tool_msg = [m for m in second if m["role"] == "tool"][0]
        self.assertIn("一年", tool_msg["content"])
        # 上一轮的问句只留用户那句话，不带召回块
        self.assertIn("仲裁时效多久", [m.get("content") for m in second])
        self.assertEqual(out.answer, "好的")


# --------------------------------------------------------------------- 3
class TestSegmentedSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_each_segment_has_id_and_links_to_raw_text(self):
        layer = make_layer(self.tmp, FakeChat("第一段摘要"), keep=1)
        for i in (1, 2, 3):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        built = layer.build_context(TurnInput(question="q1", session_id="s"))
        self.assertEqual(built.stats.summary_segments, 1)
        seg = built.summaries[0]
        self.assertTrue(seg["summary_id"].startswith("sm_"))
        self.assertEqual((seg["from_index"], seg["to_index"]), (1, 2))

        # 摘要 id → 原文 turn_id：这是"摘要与原文通过摘要 id 关联"的落地形式
        ids = layer.deps.store.summary_turn_ids(seg["summary_id"])
        self.assertEqual(ids, ["t1", "t2"])
        # 反查：原文被哪段摘要引用过
        self.assertEqual(layer.deps.store.db.summaries_of_turn("t1"),
                         [seg["summary_id"]])

    def test_new_eviction_appends_new_segment(self):
        layer = make_layer(self.tmp, FakeChat("摘要"), keep=2, budget=5000, segment=500)
        for i in range(1, 5):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        b1 = layer.build_context(TurnInput(question="q1", session_id="s"))
        self.assertEqual(b1.stats.summary_segments, 1)
        for i in (5, 6):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        b2 = layer.build_context(TurnInput(question="q2", session_id="s"))
        self.assertEqual(b2.stats.summary_segments, 2, "新挤出的轮次另起一段")
        self.assertEqual([s["to_index"] for s in b2.summaries], [2, 4])

    def test_no_duplicate_segment_on_rebuild(self):
        layer = make_layer(self.tmp, FakeChat("摘要"), keep=1, budget=5000)
        for i in (1, 2, 3):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        layer.build_context(TurnInput(question="q1", session_id="s"))
        n = len(layer.deps.store.load_summaries("s"))
        layer.build_context(TurnInput(question="q2", session_id="s"))
        self.assertEqual(len(layer.deps.store.load_summaries("s")), n,
                         "已经压过的轮次不能重复压")

    def test_over_budget_merges_segments(self):
        """段数/字数超预算时合并旧段，且合并后仍能关联到全部原文。"""
        layer = make_layer(self.tmp, FakeChat("摘" * 150), keep=1,
                           budget=200, segment=150)
        for i in (1, 2, 3):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        layer.build_context(TurnInput(question="q1", session_id="s"))
        for i in (4, 5):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        built = layer.build_context(TurnInput(question="q2", session_id="s"))

        self.assertIn("summary_merged", built.flags)
        segs = layer.deps.store.load_summaries("s")
        self.assertEqual(len(segs), 1, "超预算必须并成一段，否则每轮都白烧一次调用")
        self.assertEqual((segs[0]["from_index"], segs[0]["to_index"]), (1, 4))
        self.assertEqual(len(layer.deps.store.summary_turn_ids(segs[0]["summary_id"])), 4)

    def test_fallback_when_model_down(self):
        layer = make_layer(self.tmp, FakeChat(RuntimeError("模型炸了")), keep=1)
        for i in (1, 2, 3):
            layer.deps.store.append_turn(plain_turn(f"t{i}", i))
        built = layer.build_context(TurnInput(question="q", session_id="s"))
        self.assertIn("summary_fallback", built.flags)
        self.assertTrue(built.summary, "摘要失败也要有本地兜底")

    def test_legacy_summary_json_is_migrated(self):
        """老会话只有 summary.json（无 id）：首次读取自动升级成带 id 的段。"""
        store = MemoryStore(self.tmp)
        for i in (1, 2, 3):
            store.append_turn(plain_turn(f"t{i}", i))
        legacy = Path(self.tmp) / "s" / "summary.json"
        legacy.write_text(json.dumps({"text": "老摘要正文", "through_index": 2,
                                      "turns": 2}, ensure_ascii=False),
                          encoding="utf-8")
        store.db.clear_summaries("s")
        store.forget_cached("s")

        fresh = MemoryStore(self.tmp)
        segs = fresh.load_summaries("s")
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["text"], "老摘要正文")
        self.assertEqual(segs[0]["to_index"], 2)
        self.assertEqual(fresh.summary_turn_ids(segs[0]["summary_id"]), ["t1", "t2"])


# --------------------------------------------------------------------- 4
class TestRelationalMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_turn_written_to_db_and_jsonl(self):
        store = MemoryStore(self.tmp)
        store.append_turn(tool_turn("t1", 1))
        self.assertTrue((Path(self.tmp) / "s" / "turns.jsonl").exists())
        self.assertTrue((Path(self.tmp) / "index.db").exists())
        row = MemoryStore(self.tmp).db.load_turns("s")[0]
        self.assertEqual(row["question"], "【用户输入】\n第1个问题：公司欠薪")
        self.assertEqual(row["tool_calls"][0]["name"], "lookup_law")
        self.assertEqual(len(row["messages"]), 4)
        self.assertEqual(row["messages"][2]["role"], "tool")

    def test_jsonl_backfilled_into_db(self):
        """模拟旧版本留下的纯 JSONL：读一次就自动补进关系库。"""
        store = MemoryStore(self.tmp)
        store.append_turn(plain_turn("t1", 1))
        store.db.purge("s")                        # 库里清空，只留文件
        store.forget_cached("s")
        self.assertEqual(MemoryStore(self.tmp).db.count_turns("s"), 0)

        fresh = MemoryStore(self.tmp)
        self.assertEqual(len(fresh.load_turns("s")), 1)
        self.assertEqual(fresh.db.count_turns("s"), 1, "读的时候应顺手回填")

    def test_purge_removes_dir_and_rows(self):
        store = MemoryStore(self.tmp)
        store.append_turn(tool_turn("t1", 1))
        store.add_summary("s", "摘要", ["t1"], 1, 1)
        self.assertEqual(store.db.count_turns("s"), 1)

        store.purge("s")
        self.assertFalse((Path(self.tmp) / "s").exists())
        self.assertEqual(store.db.count_turns("s"), 0)
        self.assertEqual(store.load_turns("s"), [], "删完不能靠回填复活")
        self.assertEqual(store.load_summaries("s"), [])

    def test_purge_never_touches_root(self):
        root = Path(self.tmp)
        store = MemoryStore(root)
        store.append_turn(plain_turn("t1", 1))
        store.purge("")                            # 空会话名 → 归一化成 default
        self.assertTrue(root.exists(), "根目录必须还在")

    def test_read_does_not_create_dirs(self):
        """读操作不许在磁盘上留东西：查不存在的会话不该建目录。"""
        root = Path(self.tmp)
        store = MemoryStore(root)
        self.assertEqual(store.load_turns("ghost"), [])
        self.assertEqual(store.load_summaries("ghost"), [])
        self.assertEqual(store.load_summary("ghost")["text"], "")
        store.stats("ghost")
        self.assertFalse((root / "ghost").exists(), "只读查询建出了目录")

    def test_purged_session_does_not_resurrect(self):
        """永久删除后，任何一次读都不能把目录/数据带回来。"""
        root = Path(self.tmp)
        store = MemoryStore(root)
        store.append_turn(tool_turn("t1", 1))
        store.add_summary("s", "摘要", ["t1"], 1, 1)
        store.purge("s")
        self.assertFalse((root / "s").exists())

        store.load_turns("s")
        store.load_summaries("s")
        store.load_summary("s")
        self.assertFalse((root / "s").exists(), "读一次就把删掉的目录重建了")
        self.assertEqual(store.db.count_turns("s"), 0)

    def test_summary_ids_in_stats(self):
        store = MemoryStore(self.tmp)
        store.append_turn(plain_turn("t1", 1))
        store.add_summary("s", "摘要", ["t1"], 1, 1)
        st = store.stats("s")
        self.assertEqual(st["summary_segments"], 1)
        self.assertEqual(len(st["summary_ids"]), 1)
        self.assertEqual(st["summarized_through"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
