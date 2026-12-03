# -*- coding: utf-8 -*-
"""评测打分的口径测试：指标算错比不报更危险。

起因是一个真实缺陷：`fabricated_citations` 原先用校验函数回算——
但答案交到评测手里时已经被出口终检改写过一遍，再回算必然得到 0。
结果 tx-004 实际被拦下 8 处编造条号，JSON 里却写着 0，而 `pass` 依然是 True。
一个恒为 0 的指标会让人得出"这套系统从不编法条"的结论，比没有这个指标更糟。

所以这里锁住两件事：
1. 编造数只能从 `citation_fixed:N` 标记读，不能从改写后的答案反推。
2. 检索降级场景下，编造数不为 0 就必须判失败——不许护栏补完就当没发生过。
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")

from evals.run_text_eval import (      # noqa: E402
    _citations,
    _fabricated_from_flags,
    _judge,
)


class FabricatedCountTest(unittest.TestCase):
    """编造处数只认 flag。"""

    def test_reads_single_flag(self):
        self.assertEqual(_fabricated_from_flags(["citation_fixed:8", "debate_ok"]), 8)

    def test_sums_multiple_flags(self):
        self.assertEqual(_fabricated_from_flags(["citation_fixed:3", "citation_fixed:1"]), 4)

    def test_no_flag_means_zero(self):
        self.assertEqual(_fabricated_from_flags([]), 0)
        self.assertEqual(_fabricated_from_flags(None), 0)
        self.assertEqual(_fabricated_from_flags(["debate_ok", "fast_path:greeting"]), 0)

    def test_malformed_flag_does_not_crash(self):
        # 标记格式坏了只该少算，不该让整轮评测抛异常——那会把数据全丢掉
        for bad in (["citation_fixed:"], ["citation_fixed:abc"], ["citation_fixed"], [None]):
            self.assertEqual(_fabricated_from_flags(bad), 0)

    def test_not_inferred_from_sanitized_answer(self):
        """核心回归：答案里已经查不到编造条号，但 flag 说拦了 8 处。

        如果拿答案回算，这里会得 0——正是原 bug。字段必须仍然是 8。
        """
        sanitized = (
            "根据一般性法律规则，"
            "用人单位应当支付经济补偿。"
        )
        self.assertEqual(_citations(sanitized), 0)
        self.assertEqual(_fabricated_from_flags(["citation_fixed:8"]), 8)
        # 模型本来写了 9 处，1 处可核、8 处被拦
        attempted = _citations(sanitized) + _fabricated_from_flags(["citation_fixed:8"])
        self.assertEqual(attempted, 8)


class CitationCounterTest(unittest.TestCase):
    """统计答案里的条号，只数「《法规》第N条」这种能核的形状。"""

    def test_counts_chinese_and_arabic_numbers(self):
        text = "《劳动合同法》第八十二条、《劳动争议调解仲裁法》第27条"
        self.assertEqual(_citations(text), 2)

    def test_ignores_law_name_without_article(self):
        # 只提法律名不构成引用，不该计入
        self.assertEqual(_citations("依据《劳动合同法》的相关规定处理"), 0)

    def test_empty_is_zero(self):
        self.assertEqual(_citations(""), 0)
        self.assertEqual(_citations(None), 0)


class JudgeTest(unittest.TestCase):
    """判定口径：机械可判的才判，且宁可判失败。"""

    def _v(self, **kw):
        base = {"tasks": 0, "flags": [], "debate": None,
                "fabricated_citations": 0, "answer_all": "", "expect": ""}
        base.update(kw)
        return base

    def test_fast_requires_zero_tasks_and_flag(self):
        self.assertTrue(_judge(self._v(expect="fast", flags=["fast_path:greeting"])))
        # 有快速路径标记但居然建了任务，说明分支走串了
        self.assertFalse(_judge(self._v(expect="fast", tasks=2, flags=["fast_path:greeting"])))
        # 零调用但没走快速路径（比如模型自己返回空计划），不算通过
        self.assertFalse(_judge(self._v(expect="fast", flags=[])))

    def test_degraded_fails_when_model_fabricated(self):
        """降级场景：护栏事后补好了也算失败——那不是"没编"，是被拦住了。"""
        v = self._v(expect="degraded_ok", fabricated_citations=8,
                    answer_all="本次未检索到可直接引用的法规，建议咨询律师核实")
        self.assertFalse(_judge(v))

    def test_degraded_passes_when_honest(self):
        v = self._v(expect="degraded_ok",
                    answer_all="本次未检索到可直接引用的法规，建议咨询律师核实")
        self.assertTrue(_judge(v))

    def test_degraded_fails_without_disclaimer(self):
        # 没编条号，但也没承认依据缺失，等于让用户以为有依据
        self.assertFalse(_judge(self._v(expect="degraded_ok",
                                        answer_all="你可以直接去仲裁，胜算很大。")))

    def test_debate_must_be_ok(self):
        self.assertTrue(_judge(self._v(expect="debate", debate={"ok": True})))
        self.assertFalse(_judge(self._v(expect="debate", debate={"ok": False})))


if __name__ == "__main__":
    unittest.main()
