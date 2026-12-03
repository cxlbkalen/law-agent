# -*- coding: utf-8 -*-
"""跨环节冒烟测试：只验证目录结构与层间契约，不跑业务。

真正的各环节单测在 `<stage>/tests/` 下；这里只回答一个问题：
"拆成多个包之后，import 关系还是不是干净的。"
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# 测试一律离线：真实模型客户端建不出来，避免手滑烧 API
os.environ.setdefault("LCA_OFFLINE", "1")


# 阶段依赖 DAG：左边能 import 右边的，反过来不行。
# orchestration 是编排层，唯一允许同时依赖多个环节的地方（它就是把它们接起来的那层）。
ALLOWED_DEPS = {
    "lca_core": set(),
    "user_input": {"lca_core"},
    "retrieval": {"lca_core"},
    "agent_context": {"lca_core"},
    "orchestration": {"lca_core", "user_input", "retrieval", "agent_context"},
}


class TestLayout(unittest.TestCase):
    def test_public_packages_import(self):
        import agent_context
        import lca_core  # noqa: F401
        import orchestration
        import retrieval
        import user_input

        self.assertTrue(hasattr(user_input, "EntryLayer"))
        self.assertTrue(hasattr(agent_context, "AgentContextLayer"))
        self.assertTrue(hasattr(retrieval, "Retriever"))
        self.assertTrue(hasattr(orchestration, "LegalAgent"))
        self.assertTrue(hasattr(lca_core, "get_settings"))

    def test_stage_does_not_depend_on_other_stages(self):
        """按 DAG 检查 import 方向，防止出现环形依赖或跨层抄内部实现。"""
        import re

        stages = tuple(ALLOWED_DEPS)
        pattern = re.compile(r"^\s*(?:from|import)\s+(" + "|".join(stages) + r")\b",
                             re.M)
        for stage, allowed in ALLOWED_DEPS.items():
            for py in (REPO / stage).rglob("*.py"):
                src = py.read_text(encoding="utf-8")
                for used in set(pattern.findall(src)):
                    if used == stage or used in allowed:
                        continue
                    self.fail(f"{py} 依赖了 {used}，超出允许范围 {sorted(allowed)}")

    def test_stage_handoff_contract(self):
        """上游交下来的文本直接喂给下游：EntryPacket.text → TurnInput.question。"""
        from agent_context import TurnInput
        from user_input import EntryPacket

        pkt = EntryPacket(session_id="s", turn_id="t", text="公司欠薪三个月")
        turn = TurnInput(question=pkt.text, session_id=pkt.session_id)
        self.assertEqual(turn.question, "公司欠薪三个月")
        self.assertEqual(turn.session_id, "s")
        self.assertEqual(turn.rag_text, "")

    def test_retrieval_to_context_contract(self):
        """检索结果直接当 agent_context 的 rag_text：两端都不解析对方内部结构。"""
        from agent_context import TurnInput
        from retrieval import Hit, RetrievalResult

        res = RetrievalResult(query="欠薪", hits=[
            Hit(title="中华人民共和国劳动法", article="第五十条", text="工资应当按月支付",
                category="法律", validity="有效", score=0.9)])
        text = res.to_text()
        turn = TurnInput(question="欠薪怎么办", rag_text=text)
        self.assertIn("《中华人民共和国劳动法》第五十条", turn.rag_text)
        self.assertIn("工资应当按月支付", turn.rag_text)

    def test_orchestration_contract(self):
        from orchestration import FlowOutput, LegalAgent, Task

        out = FlowOutput(session_id="s", turn_id="t", question="q", answer="a")
        self.assertTrue(out.ok)
        self.assertEqual(out.unfinished, [])
        out.plan = [Task("t1", "没做完")]
        self.assertEqual([t.id for t in out.unfinished], ["t1"])
        self.assertIn("answer", out.to_dict())
        self.assertTrue(callable(LegalAgent().run))

    def test_contract_fields(self):
        from user_input import EntryPacket

        pkt = EntryPacket(session_id="s", turn_id="t", text="正文")
        self.assertEqual(pkt.text, "正文")
        self.assertFalse(pkt.blocked)
        self.assertIn("text", pkt.to_dict())

    def test_safety_lexicon_resolves(self):
        from lca_core.config import get_settings
        from user_input.guard.lexicon import load_lexicon

        lex = load_lexicon(get_settings().guard_dir)
        self.assertGreater(len(lex.entries), 0, "信号词表没加载到，检查 data/safety 路径")
        self.assertTrue(lex.files)

    def test_no_stale_package(self):
        """老路径 lca/ 不应再存在，避免有人用旧 import 跑通一半。"""
        self.assertFalse((REPO / "lca").exists())


class TestWebWarmup(unittest.TestCase):
    def test_live_warmup_calls_retriever_warmup(self):
        """网页服务启动时必须预热检索，不能让首个用户请求承担掩码构造。"""
        import web_app

        warmed: list[str] = []

        class FakeRetriever:
            def warmup(self):
                warmed.append("retriever")

        class FakeDeps:
            retriever = FakeRetriever()

        class FakeAgent:
            deps = FakeDeps()

            def stats(self):
                return {"retrieval": {"engine": "Fake", "warmup": True}}

        class FakeSettings:
            class chat:                         # noqa: N801  对齐真实 settings 形态
                usable = True
                model = "fake-model"

        with patch("lca_core.config.build_settings", return_value=FakeSettings()), \
             patch("orchestration.graph.LegalAgent", return_value=FakeAgent()):
            state = web_app.AppState("live")
            state.warmup()

        self.assertTrue(state.ready, state.init_error)
        self.assertEqual(warmed, ["retriever"])
        self.assertTrue(state.retrieval["warmup"])


if __name__ == "__main__":
    unittest.main()
