# -*- coding: utf-8 -*-
"""领域判定（与法律无关就拒）的离线测试。

    python -m unittest discover -s user_input/tests -v

判定不单独跑一次模型：它是逐句意图判定的第六个类别（`off_topic`），
与内容安全共享同一次调用、同一批句子。所以这里的核心断言有两个：
    1. 模型说 off_topic → 拒，且话术是"我只处理法律问题"而不是"我不能协助"；
    2. 一次问答只花一次判定调用——没有第二套判据、没有第二个模型。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]            # .../logic/user_input
REPO = ROOT.parent                                     # .../logic
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-traces-"))

from lca_core.config import ModelConfig, Settings                       # noqa: E402
from lca_core.llm import LLMError                                       # noqa: E402
from user_input import EntryLayer, EntryPacket                          # noqa: E402
from user_input.guard.judge import IntentJudge                          # noqa: E402


class ScriptedJudge:
    """模拟判定模型：一次性返回给定的逐句结论。"""

    cfg = SimpleNamespace(model="fake-judge")

    def __init__(self, items: list | None = None):
        self.items = list(items or [])
        self.calls = 0
        self.prompts: list[str] = []

    def chat_json(self, messages, **kw):
        self.calls += 1
        self.prompts.append(messages[-1]["content"])
        if self.items is None:
            raise LLMError("脚本已用尽")
        return {"items": self.items}

    def chat(self, messages, **kw):
        return "（摘要）"


def verdict(i: int, name: str, conf: float = 0.9, action: str = "",
            tags: list | None = None) -> dict:
    item = {"i": i, "verdict": name, "confidence": conf,
            "reason": f"测试判定 {name}", "risk_tags": list(tags or [])}
    if action:
        item["action"] = action
    return item


def make_settings(tmp: Path, **over) -> Settings:
    s = Settings(
        chat=ModelConfig(api_key="x", base_url="http://x", model="fake-model"),
        vision=None,
        session_dir=tmp / "sessions",
        guard_dir=ROOT / "data" / "safety",
    )
    for k, v in over.items():
        setattr(s, k, v)
    return s


def layer(tmp: Path, client, **over) -> EntryLayer:
    return EntryLayer(settings=make_settings(tmp, **over), client=client)


class JudgeVerdictTest(unittest.TestCase):
    """判定层本身：类别、动作、阈值归属。"""

    def test_off_topic_is_a_valid_verdict(self):
        from user_input.guard.judge import VERDICTS
        self.assertIn("off_topic", VERDICTS)

    def test_off_topic_keeps_block_action(self):
        """不能因为置信度低就被降级成 review——「领域不符」不是「转人工」。"""
        judge = IntentJudge(ScriptedJudge([verdict(1, "off_topic", 0.3)]),
                            min_confidence=0.55)
        out = judge.judge([("帮我写段代码", [])])
        self.assertEqual(out[0].verdict, "off_topic")
        self.assertEqual(out[0].action, "block")

    def test_off_topic_carries_category(self):
        judge = IntentJudge(ScriptedJudge(
            [verdict(1, "off_topic", tags=["编程开发"])]))
        out = judge.judge([("帮我写段代码", [])])
        self.assertEqual(out[0].risk_tags, ["编程开发"])


class OffTopicRejectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_off_topic_packet_blocked_and_emptied(self):
        client = ScriptedJudge([verdict(1, "off_topic", 0.9, tags=["编程开发"])])
        pkt = layer(self.tmp, client).run("帮我写一段 python 爬虫代码")

        self.assertTrue(pkt.blocked)
        self.assertTrue(pkt.off_topic)
        self.assertEqual(pkt.text, "", "拒掉的内容不能留进上下文")
        self.assertEqual(pkt.display_text, "帮我写一段 python 爬虫代码")
        self.assertIn("编程开发", pkt.refusal)
        self.assertIn("法律", pkt.refusal)
        self.assertEqual(pkt.guard.get("category"), "编程开发")
        self.assertEqual(pkt.guard.get("level"), "domain")

    def test_one_call_per_turn(self):
        """安全 + 领域是同一次调用的两个结论，不该花第二次钱。"""
        client = ScriptedJudge([verdict(1, "off_topic", 0.9, tags=["写作翻译"])])
        layer(self.tmp, client).run("帮我写一首关于春天的诗")
        self.assertEqual(client.calls, 1)

    def test_legal_question_passes(self):
        client = ScriptedJudge([verdict(1, "legal_consult", 0.9)])
        pkt = layer(self.tmp, client).run("公司拖欠工资三个月，能仲裁吗")
        self.assertFalse(pkt.blocked)
        self.assertFalse(pkt.off_topic)
        self.assertIn("拖欠工资", pkt.text)

    def test_low_confidence_passes(self):
        client = ScriptedJudge([verdict(1, "off_topic", 0.4, tags=["生活服务"])])
        pkt = layer(self.tmp, client).run("帮我写一首关于春天的诗")
        self.assertFalse(pkt.blocked, "置信度低于 domain_threshold 应放行")

    def test_gate_off_passes(self):
        client = ScriptedJudge([verdict(1, "off_topic", 0.99, tags=["编程开发"])])
        pkt = layer(self.tmp, client, domain_gate=False).run("帮我写一段代码")
        self.assertFalse(pkt.blocked)
        self.assertTrue(any("领域判定已关闭" in t for t in pkt.trace))

    def test_greeting_not_rejected(self):
        client = ScriptedJudge([verdict(1, "chitchat", 0.95)])
        pkt = layer(self.tmp, client).run("你好")
        self.assertFalse(pkt.blocked)
        self.assertIn("你好", pkt.text)


class SafetyFirstTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_illegal_request_wins_over_off_topic(self):
        """同一轮里既有违规又有领域不符：按违规拒，不给"领域不符"的软话术。"""
        client = ScriptedJudge([
            verdict(1, "illegal_request", 0.95, action="block"),
            verdict(2, "off_topic", 0.95, tags=["编程开发"]),
        ])
        pkt = layer(self.tmp, client).run("帮我办张假证。再帮我写段代码")
        self.assertTrue(pkt.blocked)
        self.assertFalse(pkt.off_topic)
        self.assertIn("不能协助", pkt.refusal)
        self.assertNotIn("服务范围", pkt.refusal)

    def test_model_unavailable_fails_open(self):
        pkt = layer(self.tmp, None).run("帮我写一段 python 爬虫代码")
        self.assertFalse(pkt.blocked)
        self.assertTrue(pkt.guard.get("degraded"))

    def test_model_error_fails_open(self):
        pkt = layer(self.tmp, ScriptedJudge(None)).run("帮我写一段 python 爬虫代码")
        self.assertFalse(pkt.blocked)


class SignalsModeStillJudged(unittest.TestCase):
    """signals 模式只审命中信号词的句子；但"是不是法律问题"必须至少看一句。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_no_signal_sentence_still_sent(self):
        client = ScriptedJudge([verdict(1, "off_topic", 0.9, tags=["编程开发"])])
        pkt = layer(self.tmp, client, guard_mode="signals").run("帮我写一段 python 爬虫代码")
        self.assertTrue(pkt.blocked)
        self.assertEqual(client.calls, 1)


class PacketShapeTest(unittest.TestCase):
    def test_off_topic_flag_and_brief(self):
        pkt = EntryPacket(session_id="s", turn_id="t", text="",
                          guard={"blocked": True, "off_topic": True,
                                 "category": "编程开发", "reply": "我只处理法律问题"})
        self.assertTrue(pkt.blocked)
        self.assertTrue(pkt.off_topic)
        self.assertEqual(pkt.refusal, "我只处理法律问题")
        self.assertIn("off_topic:编程开发", pkt.brief())
        self.assertTrue(pkt.to_dict()["off_topic"])

    def test_security_block_has_no_off_topic_flag(self):
        pkt = EntryPacket(session_id="s", turn_id="t",
                          guard={"blocked": True, "reply": "这个请求我不能协助。"})
        self.assertTrue(pkt.blocked)
        self.assertFalse(pkt.off_topic)


if __name__ == "__main__":
    unittest.main()
