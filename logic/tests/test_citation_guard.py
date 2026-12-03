# -*- coding: utf-8 -*-
"""出口引用检（synthesize 的幻觉硬约束）测试。

要验的是那条最容易漏的路径：**检索失败，但模型照样写出一条条号**。
提示词里已经写了"必须标注待核验"，可提示词是建议，模型不一定听；
所以出口必须有一道机械检查——引用的条号映射不回本轮命中，就地把引用换成
"建议咨询律师"，而不是删掉整句（删句等于把有用的分析也一起扔了）。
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
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-guard-traces-"))

from lca_core.config import build_settings                            # noqa: E402
from orchestration.debate.citations import article_span, sanitize_answer_citations  # noqa: E402
from orchestration.graph import LegalAgent                            # noqa: E402
from orchestration.tests.test_orchestration import (FakeEngine, FakeEntry,  # noqa: E402
                                                    FakeLLM, all_done_verify,
                                                    default_plan)
from retrieval import Hit, RetrievalResult, Retriever                 # noqa: E402

FABRICATED = ("依据《中华人民共和国劳动合同法》第八十二条，公司应支付二倍工资。\n"
              "> ⚠️ 免责提示：本内容仅为法律科普参考。")


class DownEngine:
    """检索服务挂了：有 hits 字段但为空，且 degraded=True。"""

    def __init__(self, reason: str = "向量库缺失"):
        self.reason = reason

    @property
    def available(self) -> bool:
        return True

    def check(self):
        return False, self.reason

    def search(self, query, *, top=None):
        return RetrievalResult(query=query, hits=[], degraded=True, reason=self.reason)


class RealHitEngine(FakeEngine):
    """命中里带真实条号，用来验证"引用得对就不许动"。"""

    def search(self, query, *, top=None):
        self.calls.append(query)
        return RetrievalResult(query=query, hits=[
            Hit(title="中华人民共和国劳动合同法", article="第八十二条",
                text="用人单位自用工之日起超过一个月不满一年未与劳动者订立书面劳动合同的……",
                category="法律", validity="有效", score=0.9)], elapsed_ms=1)


def run(engine, final: str, *, settings_patch=None, session: str = "g"):
    tmp = tempfile.mkdtemp()
    s = build_settings()
    s.memory_dir = Path(tmp)
    s.context_keep_recent = 5
    if settings_patch:
        settings_patch(s)
    llm = FakeLLM(plan=default_plan(), verifies=[all_done_verify()], final=final)
    agent = LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                       retriever=Retriever(engine), max_rounds=1, max_tasks=5)
    return agent.run("公司没签合同能要二倍工资吗", session_id=session)


class CitationGuardTest(unittest.TestCase):
    def test_fabricated_article_is_neutralized_when_rag_down(self):
        out = run(DownEngine(), FABRICATED)
        self.assertNotIn("第八十二条", out.answer, "检索挂了还写出条号：必须拦")
        self.assertIn("一般性法律规则", out.answer)
        self.assertNotIn("〔", out.answer, "绝不向用户吐占位符")
        self.assertIn("咨询执业律师", out.answer, "末尾说明段要保留咨询律师的建议")
        self.assertIn("二倍工资", out.answer, "只换引用，分析本身要留下")
        self.assertTrue(any(f.startswith("citation_fixed:") for f in out.flags), out.flags)

    def test_same_answer_passes_when_hit_exists(self):
        out = run(RealHitEngine(), FABRICATED)
        self.assertIn("第八十二条", out.answer, "命中里有这条，引用是对的，不许改")
        self.assertFalse(any(f.startswith("citation_fixed:") for f in out.flags), out.flags)

    def test_guard_covers_non_debate_turns(self):
        """不只是辩论轮。普通轮次编条号同样是硬伤。"""
        out = run(DownEngine(), FABRICATED)
        self.assertIsNone(out.debate)
        self.assertIn("咨询执业律师", out.answer)

    def test_answer_without_citation_untouched(self):
        text = "建议先固定劳动关系证据，再申请仲裁。\n> ⚠️ 免责提示：仅供参考。"
        out = run(DownEngine(), text)
        self.assertIn(text.split("\n")[0], out.answer)
        self.assertFalse(any(f.startswith("citation_fixed:") for f in out.flags))

    def test_can_be_turned_off(self):
        out = run(DownEngine(), FABRICATED,
                  settings_patch=lambda s: setattr(s, "answer_citation_check", False))
        self.assertIn("第八十二条", out.answer)
        self.assertFalse(any(f.startswith("citation_fixed:") for f in out.flags))

    def test_degraded_hint_is_injected_into_synthesis_prompt(self):
        """提示词这一层也要说清楚：拿不到依据就别假装拿到了。"""
        seen: list[str] = []

        class Recorder(FakeLLM):
            def complete(self, messages, **kw):
                user = "\n".join(str(m.get("content") or "") for m in messages)
                if "【本轮子任务】" not in user:
                    seen.append(user)
                return super().complete(messages, **kw)

        tmp = tempfile.mkdtemp()
        s = build_settings()
        s.memory_dir = Path(tmp)
        agent = LegalAgent(settings=s, client=Recorder(plan=default_plan(),
                                                      verifies=[all_done_verify()],
                                                      final=FABRICATED),
                           entry=FakeEntry(), retriever=Retriever(DownEngine()),
                           max_rounds=1)
        agent.run("公司没签合同能要二倍工资吗", session_id="hint")
        blob = "\n".join(seen)
        self.assertIn("检索服务不可用", blob)
        self.assertIn("建议咨询律师核实", blob)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class ArticleNumberTest(unittest.TestCase):
    """条号级校验曾经是死的：只比法名，不比条号。

    根因是 cn_number() 只认纯数字/纯中文数字，而 Hit.article 存的是「第三十八条」——
    带「第」「条」解析失败返回 None，匹配条件里 `h_art is None` 恒真，
    于是同一部法里只要检出任何一条，答案里写哪一条都算"可核"。
    这直接违背最初的需求：答案里的条号必须能在 Hit 里找到出处。
    """

    def _hit(self, article: str, title="《中华人民共和国劳动合同法》"):
        return Hit(title=title + article, article=article, text="条文",
                   category="法律", validity="有效", score=0.9)

    def test_same_law_different_article_must_be_blocked(self):
        hit = self._hit("第三十八条")
        good = "依《中华人民共和国劳动合同法》第三十八条，劳动者可以解除。"
        bad = "依《中华人民共和国劳动合同法》第八十七条，应支付赔偿金。"
        self.assertEqual(sanitize_answer_citations(good, [hit])[1], 0)
        self.assertEqual(sanitize_answer_citations(bad, [hit])[1], 1,
                         "检到第38条不等于第87条也有出处")

    def test_arabic_and_chinese_are_equivalent(self):
        hit = self._hit("第38条")
        ans = "依《中华人民共和国劳动合同法》第三十八条，劳动者可以解除。"
        self.assertEqual(sanitize_answer_citations(ans, [hit])[1], 0)

    def test_range_hit_covers_inner_article(self):
        hit = self._hit("第三十六条至第三十八条",
                        title="《最高人民法院关于审理劳动争议案件适用法律问题的解释（一）》")
        ans = "依《最高人民法院关于审理劳动争议案件适用法律问题的解释（一）》第三十七条。"
        self.assertEqual(article_span(hit.article), (36, 38))
        self.assertEqual(sanitize_answer_citations(ans, [hit])[1], 0,
                         "区间命中应当覆盖区间内的条号")

    def test_range_hit_does_not_cover_outer_article(self):
        hit = self._hit("第三十六条至第三十八条",
                        title="《最高人民法院关于审理劳动争议案件适用法律问题的解释（一）》")
        ans = "依《最高人民法院关于审理劳动争议案件适用法律问题的解释（一）》第三十九条。"
        self.assertEqual(sanitize_answer_citations(ans, [hit])[1], 1)

    def test_unparseable_hit_falls_back_to_title(self):
        # 解析不了时退回按法名判断，避免把本来能核的引用误伤
        hit = self._hit("某些特殊编号")
        ans = "依《中华人民共和国劳动合同法》第三十八条。"
        self.assertIsNone(article_span(hit.article))
        self.assertEqual(sanitize_answer_citations(ans, [hit])[1], 0)

    def test_no_hits_blocks_every_article(self):
        ans = "依《中华人民共和国劳动合同法》第八十二条，应付二倍工资。"
        self.assertEqual(sanitize_answer_citations(ans, [])[1], 1)


if __name__ == "__main__":
    unittest.main()
