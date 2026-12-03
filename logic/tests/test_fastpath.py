# -*- coding: utf-8 -*-
"""入口快速路径与 verify 规则模式的测试。

核心诉求：寒暄不该花 3–5 次串行模型调用；真正的问题即使省掉 verify 的模型调用，
也不能把"没产出/没依据"误判成完成。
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
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-fast-"))

from lca_core.config import build_settings                            # noqa: E402
from orchestration.fastpath import (FAST_CLARIFY, FAST_GREETING,      # noqa: E402
                                    detect_fast, detect_solo)
from orchestration.graph import LegalAgent                            # noqa: E402
from orchestration.tests.test_orchestration import (FakeEngine, FakeEntry,  # noqa: E402
                                                    FakeLLM, all_done_verify,
                                                    default_plan)
from retrieval import Hit, RetrievalResult, Retriever                  # noqa: E402


def make_agent(mode: str = "model"):
    s = build_settings()
    s.memory_dir = Path(tempfile.mkdtemp())
    s.context_keep_recent = 5
    s.verify_mode = mode
    llm = FakeLLM(plan=default_plan(), verifies=[all_done_verify()],
                  task_answer="已梳理欠薪月份与金额，并列出劳动关系认定的待查要点。" * 2,
                  final="【最终答复】\n> ⚠️ 免责提示：仅供参考。")
    return LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                      retriever=Retriever(FakeEngine()), max_rounds=3), llm


class DetectTest(unittest.TestCase):
    def test_greetings(self):
        for text in ("你好", "您好", "在吗", "谢谢", "早上好", "hi"):
            self.assertEqual(detect_fast(text), FAST_GREETING, text)

    def test_clarifications(self):
        for text in ("你是谁", "你能做什么", "有什么功能", "怎么用"):
            self.assertEqual(detect_fast(text), FAST_CLARIFY, text)

    def test_legal_hint_wins(self):
        """只要沾一点法律线索就走完整链：误判成寒暄的代价远大于多花几秒。"""
        for text in ("我合同有问题", "公司欠薪怎么办", "离婚要多久", "仲裁时效",
                     "你好，我想问一下劳动合同的事"):
            self.assertEqual(detect_fast(text), "", text)

    def test_long_text_is_not_fast(self):
        self.assertEqual(detect_fast("你好" * 20), "")


class FastPathTest(unittest.TestCase):
    def test_greeting_uses_zero_model_calls(self):
        agent, llm = make_agent()
        out = agent.run("你好", session_id="fast1")
        self.assertTrue(any(f.startswith("fast_path:") for f in out.flags), out.flags)
        self.assertEqual(llm.plan_calls + llm.verify_calls + llm.final_calls
                         + len(llm.task_calls), 0, "寒暄不该调模型")
        self.assertEqual(out.plan, [])
        self.assertIn("免责提示", out.answer)

    def test_clarify_answers_capability(self):
        agent, _ = make_agent()
        out = agent.run("你是谁", session_id="fast2")
        self.assertIn("fast_path:clarify", out.flags)
        self.assertIn("法律咨询助手", out.answer)

    def test_real_question_does_not_shortcut(self):
        agent, llm = make_agent()
        # 多个子问 → 必须走完整规划链，不能被 anything 短路
        out = agent.run("公司拖欠工资能仲裁吗？需要哪些证据？", session_id="fast3")
        self.assertFalse(any(f.startswith("fast_path:") for f in out.flags))
        self.assertGreater(llm.plan_calls + llm.verify_calls + llm.final_calls
                           + len(llm.task_calls), 0)


class SoloDetectTest(unittest.TestCase):
    """单场景判定必须保守：漏判只多花几十秒，误判会漏答一个真问题。"""

    def test_single_scenario_is_solo(self):
        for text in ("自行车追尾电动车怎么办",
                     "公司拖欠我三个月工资，能仲裁吗",
                     "离婚要多久",
                     "租房押金不退怎么维权"):
            self.assertTrue(detect_solo(text), text)

    def test_multi_part_is_not_solo(self):
        for text in ("公司拖欠工资能仲裁吗？需要哪些证据？",
                     "自行车追尾电动车，责任怎么划分、赔偿哪些项目、要不要报警",
                     "离婚时房产、抚养权、债务分别怎么处理",
                     "签约前要注意什么；违约了怎么办"):
            self.assertFalse(detect_solo(text), text)

    def test_compare_temporal_reference_not_solo(self):
        for text in ("这两个法典的优先级",
                     "比较民法典与合同法的效力层级",
                     "2015 年当时法律怎么规定",
                     "上述两个条款冲突时适用哪个"):
            self.assertFalse(detect_solo(text), text)

    def test_article_number_goes_to_strong_path(self):
        """法名+条号交给强实体旁路，单场景路径不抢它。"""
        self.assertFalse(detect_solo("《民法典》第五百七十七条怎么规定"))
        self.assertFalse(detect_solo("宪法第一条"))

    def test_greeting_is_not_solo(self):
        self.assertFalse(detect_solo("你好"))
        self.assertFalse(detect_solo(""))


class SoloRouteTest(unittest.TestCase):
    """单场景直答：一次检索 + 一次生成。"""

    def test_one_model_call_and_one_retrieval(self):
        agent, llm = make_agent()
        out = agent.run("自行车追尾电动车怎么办", session_id="solo1")
        self.assertIn("solo_route", out.flags, out.flags)
        self.assertEqual(llm.plan_calls, 0, "单场景不该再拆任务")
        self.assertEqual(len(llm.task_calls), 0, "单场景不该有子任务生成")
        self.assertEqual(llm.verify_calls, 0, "单场景不该校验子任务")
        self.assertEqual(llm.final_calls, 1, "只保留一次生成")
        self.assertEqual(out.stats.task_llm_calls, 1)
        self.assertEqual(out.stats.rag_calls, 1, "只检索一次")
        self.assertEqual(len(out.plan), 1, "对外如实记成一个任务")
        self.assertTrue(out.ok)

    def test_empty_answer_falls_back_to_full_chain(self):
        """模型这一跳空产出时必须退回完整链，不能留白屏。"""
        agent, llm = make_agent()
        llm.final = ""
        out = agent.run("自行车追尾电动车怎么办", session_id="solo2")
        self.assertTrue(any(f.startswith("solo_fallback") for f in out.flags),
                        out.flags)
        self.assertGreaterEqual(llm.plan_calls, 1, "回退后应重新规划")

    def test_switch_off_restores_full_chain(self):
        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        s.solo_route = False
        llm = FakeLLM(plan=default_plan(), verifies=[all_done_verify()],
                      task_answer="要点。" * 20, final="【最终答复】")
        agent = LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                           retriever=Retriever(FakeEngine()))
        out = agent.run("自行车追尾电动车怎么办", session_id="solo3")
        self.assertNotIn("solo_route", out.flags)
        self.assertEqual(llm.plan_calls, 1, "关掉开关应回到拆任务的老链路")


class StrongArticlePathTest(unittest.TestCase):
    def test_exact_law_article_bypasses_plan_and_tasks(self):
        class ExactEngine(FakeEngine):
            def exact_lookup(self, law, number, label=""):
                return RetrievalResult(
                    query=label, elapsed_ms=1,
                    hits=[Hit(title=law, article=label or f"第{number}条",
                              text=(label or f"第{number}条") + " 当事人一方不履行合同义务……",
                              category="法律", validity="有效", score=1.0,
                              routes=["exact_sql"], article_hit=True)])

        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        llm = FakeLLM(final="《民法典》第五百七十七条：当事人一方不履行合同义务……\n> ⚠️ 免责提示：仅供参考。")
        agent = LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                           retriever=Retriever(ExactEngine()))
        out = agent.run("《民法典》第五百七十七条具体是怎么规定的？",
                        session_id="strong-1")
        self.assertIn("strong_article_bypass", out.flags)
        self.assertEqual(llm.plan_calls, 0, "强实体不该再调用 planner")
        self.assertEqual(llm.verify_calls, 0, "强实体不该再校验子任务")
        self.assertEqual(len(llm.task_calls), 0, "强实体不该拆成子任务")
        self.assertEqual(llm.final_calls, 1, "只保留一次短答复生成")


class VerifyRulesTest(unittest.TestCase):
    def test_rules_mode_skips_model_verify(self):
        agent, llm = make_agent(mode="rules")
        out = agent.run("公司拖欠工资能仲裁吗？需要哪些证据？", session_id="rules1")
        self.assertEqual(llm.verify_calls, 0, "规则模式不该调校验模型")
        self.assertEqual(out.stats.rounds, 1)

    def test_rules_mode_still_detects_missing_rag(self):
        """规则模式要挡住"要法条却一条没检到"这种最常见的假完成。"""
        from retrieval import RetrievalResult
        from retrieval.engine import NullEngine

        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        s.verify_mode = "rules"
        llm = FakeLLM(plan=default_plan(), verifies=[all_done_verify()],
                      final="【最终答复】")
        agent = LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                           retriever=Retriever(NullEngine()), max_rounds=1)
        out = agent.run("公司拖欠工资能仲裁吗", session_id="rules2")
        self.assertTrue(out.unfinished, "没有法条依据就不该判全部完成")


class UnrecoverableVerifyTest(unittest.TestCase):
    """检索不可用时不许重试：重试只是把同样的失败再买一遍。"""

    def test_degraded_rag_task_is_not_retried(self):
        from retrieval import RetrievalResult

        class BrokenEngine(FakeEngine):
            def search(self, query, *, top=None):
                return RetrievalResult(query=query, degraded=True, reason="引擎炸了")

        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        s.verify_mode = "rules"
        s.solo_route = False
        llm = FakeLLM(
            plan={"tasks": [{"id": "t1", "goal": "找法条", "needs_rag": True,
                             "query": "侵权责任"}]},
            task_answer="这一段足够长的分析结论文字，用于通过长度校验。")
        agent = LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                           retriever=Retriever(BrokenEngine()), max_rounds=3)
        out = agent.run("公司拖欠工资能仲裁吗？需要哪些证据？", session_id="nr1")
        self.assertEqual(out.stats.rounds, 1, "检索不可用时不该再跑第 2 轮")
        self.assertEqual(len(llm.task_calls), 1, "同一个必然失败的任务不该重跑")
        self.assertTrue(any(f.startswith("retry_skipped") for f in out.flags),
                        out.flags)
        self.assertTrue(out.unfinished, "跳过重试不等于假装完成")

    def test_empty_rag_is_still_retried(self):
        """库中未命中是可能靠换检索词救回来的，不能一并判死。"""
        from retrieval import RetrievalResult

        class EmptyEngine(FakeEngine):
            def search(self, query, *, top=None):
                return RetrievalResult(query=query, hits=[])

        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        s.verify_mode = "rules"
        s.solo_route = False
        llm = FakeLLM(
            plan={"tasks": [{"id": "t1", "goal": "找法条", "needs_rag": True,
                             "query": "侵权责任"}]},
            task_answer="这一段足够长的分析结论文字，用于通过长度校验。")
        agent = LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                           retriever=Retriever(EmptyEngine()), max_rounds=3)
        out = agent.run("公司拖欠工资能仲裁吗？需要哪些证据？", session_id="nr2")
        self.assertGreater(len(llm.task_calls), 1, "零命中应该允许换词重试")
        self.assertGreater(out.stats.rounds, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
