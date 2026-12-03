# -*- coding: utf-8 -*-
"""延迟预算测试。

token 预算管"这轮花多少钱"，延迟预算管"用户等多久"。后者以前被低估得最厉害：
重试只看轮数上限（3 轮），一轮真调模型 8 秒的话，最坏情况就是 24 秒——
用户早就关页面了，而系统还在勤恳地 revise 第二轮。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core.config import build_settings                            # noqa: E402
from orchestration.graph import LegalAgent                            # noqa: E402
from retrieval import Retriever                                      # noqa: E402
from orchestration.tests.test_orchestration import (FakeEngine, FakeEntry,  # noqa: E402
                                                    FakeLLM, all_done_verify,
                                                    default_plan, verify)

NEVER_DONE = verify([("t1", True), ("t2", False)], "补上仲裁时效的起算与例外")


def agent(budget_ms: int, verifies=None, final="【最终答复】\n> ⚠️ 免责提示：仅供参考。"):
    s = build_settings()
    s.memory_dir = Path(tempfile.mkdtemp())
    s.context_keep_recent = 5
    s.latency_budget_ms = budget_ms
    # 这些用例验的是"重试预算"，必须走完整链（单场景直答没有 revise 环节）
    s.solo_route = False
    llm = FakeLLM(plan=default_plan(), verifies=verifies or [NEVER_DONE], final=final)
    return LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                      retriever=Retriever(FakeEngine()), max_rounds=3), llm


class LatencyBudgetTest(unittest.TestCase):
    def test_revise_is_skipped_when_time_is_up(self):
        a, llm = agent(budget_ms=1)          # 一开局就把预算耗光
        out = a.run("公司拖欠工资能仲裁吗", session_id="lat")
        self.assertEqual(out.stats.rounds, 1, "时间不够就不该再跑一轮校验")
        self.assertEqual(llm.verify_calls, 1, "只校验一次就收口")
        self.assertEqual([t.id for t in out.unfinished], ["t2"], "未完成要如实带出来")

    def test_flag_explains_early_exit(self):
        a, _ = agent(budget_ms=1)
        out = a.run("公司拖欠工资能仲裁吗", session_id="lat2")
        self.assertTrue(any(f.startswith("latency_over:") for f in out.flags), out.flags)
        self.assertTrue(any("延迟预算用尽" in t for t in out.trace), out.trace)

    def test_revise_happens_when_there_is_room(self):
        a, llm = agent(budget_ms=60000)
        out = a.run("公司拖欠工资能仲裁吗", session_id="lat3")
        self.assertGreaterEqual(out.stats.rounds, 2, "时间充裕就该按轮数上限重试")
        self.assertGreaterEqual(llm.verify_calls, 2)

    def test_does_not_cut_when_work_is_done(self):
        a, _ = agent(budget_ms=1, verifies=[all_done_verify()])
        out = a.run("公司拖欠工资能仲裁吗", session_id="lat4")
        self.assertEqual(out.unfinished, [])
        self.assertEqual(out.stats.rounds, 1)

    def test_zero_means_unlimited(self):
        a, llm = agent(budget_ms=0)
        out = a.run("公司拖欠工资能仲裁吗", session_id="lat5")
        self.assertGreaterEqual(out.stats.rounds, 2, "0 表示不限时间，行为与旧版一致")
        self.assertFalse(any(f.startswith("latency_over:") for f in out.flags))

    def test_debate_skipped_when_latency_is_short(self):
        """时间不够时连辩论都不开：三个模型串行跑不完的活，开了只是让用户多等。"""
        from orchestration.demo import DemoClient

        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        s.latency_budget_ms = 1              # 剩余时间瞬间归零
        s.debate_min_latency_ms = 4000
        client = DemoClient(debate=True)
        a = LegalAgent(settings=s, client=client, entry=FakeEntry(),
                       retriever=Retriever(FakeEngine()), max_rounds=1)
        out = a.run("公司拖欠我三个月工资，能认定劳动关系吗", session_id="lat6")
        self.assertIsNone(out.debate, "时间不够不该开辩论")
        self.assertEqual(client.debate_calls, [], "一个辩论角色都不该调")


if __name__ == "__main__":
    unittest.main(verbosity=2)
