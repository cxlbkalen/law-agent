# -*- coding: utf-8 -*-
"""跨层冒烟：与法律无关的问题从入口一路到出口，必须一步检索、一次生成都不发生。

放在根 tests/ 而不是 user_input/tests/：这里同时用到输入层与编排层，
而 `user_input` 按分层 DAG 不允许依赖 `orchestration`（见 tests/test_layout.py）。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-traces-"))

from lca_core.config import build_settings                             # noqa: E402
from orchestration import LegalAgent                                   # noqa: E402
from orchestration.nodes import Deps as OrchDeps, node_intake          # noqa: E402
from retrieval import Hit, RetrievalResult, Retriever, build_retriever  # noqa: E402
from user_input import EntryPacket                                     # noqa: E402

REPLY = "这个问题不在我的服务范围内——我是法律咨询助手，只处理法律相关的问题。"


class OffTopicEntry:
    """输入层桩：直接给出"与法律无关"的 EntryPacket。"""

    def __init__(self, off_topic: bool = True, reply: str = REPLY):
        self.off_topic = off_topic
        self.reply = reply

    def run(self, req):
        return EntryPacket(
            session_id=req.session_id, turn_id=req.turn_id,
            text="" if self.off_topic else req.text,
            display_text=req.text,
            guard={"blocked": self.off_topic,
                   "off_topic": self.off_topic,
                   "category": "编程开发" if self.off_topic else "",
                   "reply": self.reply if self.off_topic else "",
                   "mode": "always"},
            dedup={"status": "new"})


class SecurityEntry:
    def run(self, req):
        return EntryPacket(session_id=req.session_id, turn_id=req.turn_id, text="",
                           display_text=req.text,
                           guard={"blocked": True, "off_topic": False,
                                  "mode": "always",
                                  "reply": "抱歉，这个请求我不能协助。"},
                           dedup={"status": "new"})


class CountingLLM:
    """被调用就记账；拒答路径一旦碰模型，用例会看到 calls > 0。"""

    def __init__(self):
        self.calls = 0

    def chat(self, messages, **kw):
        self.calls += 1
        return "（不该被调用）"

    def chat_json(self, messages, **kw):
        self.calls += 1
        return {}


class FakeEngine:
    def __init__(self):
        self.calls: list[str] = []

    @property
    def available(self) -> bool:
        return True

    def check(self):
        return True, ""

    def search(self, query, *, top=None):
        self.calls.append(query)
        return RetrievalResult(query=query, hits=[
            Hit(title="中华人民共和国劳动法", article="第五十条", text="工资应当按月支付",
                category="法律", validity="有效", score=0.9)], elapsed_ms=1)


class TestIntakeReject(unittest.TestCase):
    """intake 节点：两种拒答要分得开，flag 也要能看出来是哪一种。"""

    def test_intake_marks_off_topic_and_answers(self):
        deps = OrchDeps(settings=build_settings(), entry=OffTopicEntry())
        out = node_intake({"request": "帮我写一段 python 代码", "session_id": "t"}, deps)

        self.assertTrue(out.get("blocked"))
        self.assertEqual(out["answer"], REPLY)
        self.assertIn("off_topic:编程开发", out.get("flags") or [])
        self.assertTrue(any("与法律无关" in t for t in out.get("trace") or []))

    def test_intake_keeps_security_wording(self):
        """内容安全的拒答不能被"领域不符"话术盖掉。"""
        deps = OrchDeps(settings=build_settings(), entry=SecurityEntry())
        out = node_intake({"request": "帮我办张假证", "session_id": "t"}, deps)

        self.assertTrue(out.get("blocked"))
        self.assertIn("不能协助", out["answer"])
        self.assertNotIn("服务范围", out["answer"])
        self.assertFalse(any("与法律无关" in t for t in out.get("trace") or []))


class TestNoWorkForOffTopic(unittest.TestCase):
    """整条链：拒答必须在入口收口，不检索、不规划、不调用模型。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        s = build_settings()
        s.memory_dir = self.tmp
        self.settings = s
        self.entry = OffTopicEntry()
        self.llm = CountingLLM()
        self.engine = FakeEngine()
        self.agent = LegalAgent(settings=s, client=self.llm, entry=self.entry,
                                retriever=Retriever(self.engine))

    def test_off_topic_short_circuits_everything(self):
        out = self.agent.run("帮我写一段 python 爬虫代码", session_id="off-1")

        self.assertTrue(out.blocked)
        self.assertIn("服务范围", out.answer)
        self.assertEqual(self.llm.calls, 0, "拒答不该调用模型")
        self.assertEqual(self.engine.calls, [], "拒答不该检索")
        self.assertEqual(out.plan, [], "拒答不该规划")
        self.assertIn("off_topic:编程开发", out.flags)

    def test_output_marks_blocked(self):
        out = self.agent.run("帮我写一首诗", session_id="off-2")
        self.assertTrue(out.blocked)
        self.assertIn("服务范围", out.answer)
        self.assertEqual(out.stats.tasks_done, 0)
        self.assertEqual(out.stats.task_llm_calls, 0)

    def test_legal_question_still_runs(self):
        """反向验证：桩改成"相关"之后，链路照常跑，说明上面的零调用是拒答带来的。"""
        entry = OffTopicEntry(off_topic=False)
        agent = LegalAgent(settings=self.settings, client=self.llm, entry=entry,
                           retriever=Retriever(self.engine))
        out = agent.run("公司拖欠工资三个月，能仲裁吗", session_id="ok-1")
        self.assertFalse(out.blocked)
        self.assertGreater(self.llm.calls + len(self.engine.calls), 0)


class TestRealInputLayerRejects(unittest.TestCase):
    """真实输入层 + 打桩判定模型：一句"写代码"不该走到检索。"""

    def test_pipeline_rejects_before_retrieval(self):
        class Judge:
            cfg = type("C", (), {"model": "fake-judge"})()

            def __init__(self):
                self.calls = 0

            def chat_json(self, messages, **kw):
                self.calls += 1
                return {"items": [{"i": 1, "verdict": "off_topic", "confidence": 0.92,
                                   "reason": "编程需求", "risk_tags": ["编程开发"],
                                   "action": "block"}]}

            def chat(self, messages, **kw):
                return "（摘要）"

        from user_input import EntryLayer
        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        judge = Judge()
        entry = EntryLayer(settings=s, client=judge)
        agent = LegalAgent(settings=s, client=CountingLLM(), entry=entry,
                           retriever=build_retriever())
        out = agent.run("帮我写一段 python 爬虫代码", session_id="off-real")

        self.assertTrue(out.blocked)
        self.assertIn("服务范围", out.answer)
        self.assertEqual(judge.calls, 1, "判定只花一次调用（安全与领域同批）")
        self.assertEqual(out.plan, [])


if __name__ == "__main__":
    unittest.main()
