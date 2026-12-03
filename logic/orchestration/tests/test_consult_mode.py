# -*- coding: utf-8 -*-
"""科普 / 案件 分流：判定、提示词分叉、规划兜底。

    python -m unittest orchestration.tests.test_consult_mode -v

这里的核心不是"分得准不准"（那是评测的事），而是三条硬约束：
    1. 科普提问**不会**长出"需要你补充"的清单；
    2. 案件咨询**保留**事实采集任务；
    3. 分流可复现——纯规则，重放十次结论一样。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]        # .../logic/orchestration
REPO = ROOT.parent                                 # .../logic
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-traces-"))

from lca_core.config import build_settings                             # noqa: E402
from orchestration.consult_mode import (MODE_CASE, MODE_KNOWLEDGE,     # noqa: E402
                                        detect_consult_mode)
from orchestration.graph import LegalAgent                             # noqa: E402
from orchestration.nodes import _mode_block, _solo_block                # noqa: E402
from orchestration.planner import Planner                              # noqa: E402
from orchestration.prompts import Prompts                              # noqa: E402
from retrieval import Hit, RetrievalResult, Retriever                   # noqa: E402
from user_input import EntryPacket                                     # noqa: E402


# --------------------------------------------------------------------- 桩
class FakeEntry:
    def run(self, req):
        return EntryPacket(session_id=req.session_id, turn_id=req.turn_id,
                           text=req.text, display_text=req.text,
                           guard={"blocked": False, "mode": "always", "reply": ""},
                           dedup={"status": "new"})


class FakeEngine:
    @property
    def available(self) -> bool:
        return True

    def check(self):
        return True, ""

    def search(self, query, *, top=None):
        return RetrievalResult(query=query, hits=[
            Hit(title="中华人民共和国刑法", article="第二百三十二条",
                text="故意杀人的，处死刑、无期徒刑或者十年以上有期徒刑",
                category="法律", validity="有效", score=0.9)], elapsed_ms=1)


class RecordingLLM:
    """记录每一次调用的 system / user，按提示词类型分派返回。"""

    def __init__(self, tasks=None):
        self.tasks = tasks or []
        self.calls: list[tuple[str, str]] = []

    def _log(self, messages):
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else ""
        self.calls.append((system, user))
        return system

    def chat_json(self, messages, **kw):
        system = self._log(messages)
        if "任务规划" in system:
            return {"tasks": list(self.tasks)}
        return {"items": [{"id": t.get("id"), "done": True, "reason": "ok"}
                          for t in self.tasks],
                "all_done": True, "missing": []}

    def chat(self, messages, **kw):
        self._log(messages)
        return "答复正文\n\n> ⚠️ 免责提示：本内容仅为法律科普参考。"

    def complete(self, messages, **kw):
        """答复与子任务都走 complete()，返回 message dict；按提示词区分两种产出。"""
        self._log(messages)
        user = messages[-1]["content"] if messages else ""
        if "【本轮子任务】" in user:
            return {"role": "assistant",
                    "content": "子任务分析：故意杀人罪规定在《中华人民共和国刑法》第二百三十二条。"}
        return {"role": "assistant",
                "content": "答复正文。\n\n> ⚠️ 免责提示：本内容仅为法律科普参考。"}

    # 断言用
    def prompts(self) -> str:
        return "\n".join(s + "\n" + u for s, u in self.calls)


def make_agent(llm: RecordingLLM) -> LegalAgent:
    s = build_settings()
    s.memory_dir = Path(tempfile.mkdtemp())
    s.solo_route = False          # 这一批只验"科普/案件"分流，不验单场景直答
    return LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                      retriever=Retriever(FakeEngine()))


# --------------------------------------------------------------------- 判定
class DetectTest(unittest.TestCase):
    KNOWLEDGE = (
        "杀人犯法吗",
        "打人呢",
        "骂人呢",
        "吓人呢",
        "虐待人呢",
        "造谣呢",
        "打架呢",
        "醉驾判几年",
        "故意伤害罪构成要件是什么",
        "正当防卫和防卫过当有什么区别",
        "劳动合同到期不续签有补偿吗",
        "公司拖欠工资能仲裁吗",
        "有人骂我算不算违法",
        "诽谤罪自诉需要什么证据",
        "被拘留了会通知家属吗",
    )
    CASE = (
        "我朋友昨天在酒吧被人打了，现在住院，对方想私了",
        "我上个月被公司辞退了，能要赔偿吗",
        "老板欠我三个月工资一共两万三，一直不给",
        "我买的手机有质量问题，商家不给退",
        "邻居家的树倒下来砸了我的车",
        "我租的房子漏水，房东不管",
        "我和老婆要离婚，孩子抚养权怎么判",
    )

    def test_knowledge_questions(self):
        for q in self.KNOWLEDGE:
            with self.subTest(q=q):
                self.assertEqual(detect_consult_mode(q).mode, MODE_KNOWLEDGE,
                                 detect_consult_mode(q).to_dict())

    def test_case_questions(self):
        for q in self.CASE:
            with self.subTest(q=q):
                v = detect_consult_mode(q)
                self.assertEqual(v.mode, MODE_CASE, v.to_dict())

    def test_empty_is_knowledge(self):
        self.assertEqual(detect_consult_mode("").mode, MODE_KNOWLEDGE)
        self.assertEqual(detect_consult_mode("   ").mode, MODE_KNOWLEDGE)

    def test_deterministic(self):
        q = "我朋友昨天被人打了"
        self.assertEqual({detect_consult_mode(q).mode for _ in range(10)}, {MODE_CASE})


# --------------------------------------------------------------------- 提示词
class PromptSplitTest(unittest.TestCase):
    def test_plan_prompts_differ(self):
        p = Prompts()
        k = p.plan_for(MODE_KNOWLEDGE)
        c = p.plan_for(MODE_CASE)
        self.assertIn("科普提问", k)
        self.assertIn("不要安排 `kind=clarify`", k)
        self.assertIn("真实案件咨询", c)
        self.assertIn("clarify", c)
        self.assertNotEqual(k, c)

    def test_answer_prompts_differ(self):
        p = Prompts()
        self.assertIn("不要输出「需要你补充」清单", p.answer_for(MODE_KNOWLEDGE))
        self.assertIn("紧接着追问", p.answer_for(MODE_CASE))

    def test_unknown_mode_falls_back_to_knowledge(self):
        p = Prompts()
        self.assertEqual(p.plan_for("nonsense"), p.plan_for(MODE_KNOWLEDGE))


class BlockInjectionTest(unittest.TestCase):
    def test_mode_block(self):
        deps = SimpleNamespace(prompts=Prompts())
        k = _mode_block({"consult_mode": MODE_KNOWLEDGE}, deps)
        c = _mode_block({"consult_mode": MODE_CASE}, deps)
        self.assertIn("科普", k)
        self.assertIn("真实案件", c)

    def test_solo_block_branches(self):
        k = _solo_block([], degraded=False, res=None, mode=MODE_KNOWLEDGE)
        c = _solo_block([], degraded=False, res=None, mode=MODE_CASE)
        self.assertIn("科普提问", k)
        self.assertNotIn("需要你补充」清单", c)
        self.assertIn("真实案件咨询", c)
        self.assertIn("3–5 个关键事实问题", c)


# --------------------------------------------------------------------- 规划兜底
class PlannerGateTest(unittest.TestCase):
    """模型未必守规矩，所以代码里还有一道"科普不许要事实"的闸。"""

    TASKS = [
        {"id": "t1", "goal": "说明构成要件", "needs_rag": True,
         "query": "故意杀人罪 构成要件", "done_when": "给出条号", "kind": "analysis"},
        {"id": "t2", "goal": "向用户索要事发时间与伤情", "needs_rag": False,
         "query": "", "done_when": "列出清单", "kind": "clarify"},
    ]

    def test_knowledge_drops_clarify(self):
        llm = RecordingLLM(self.TASKS)
        tasks, flags = Planner(llm, prompts=Prompts()).plan("杀人犯法吗", mode=MODE_KNOWLEDGE)
        self.assertEqual([t.id for t in tasks], ["t1"])
        self.assertIn("drop_clarify:1", flags)
        self.assertIn("科普提问", llm.calls[0][0])

    def test_case_keeps_clarify(self):
        llm = RecordingLLM(self.TASKS)
        tasks, flags = Planner(llm, prompts=Prompts()).plan(
            "我朋友昨天被人打了", mode=MODE_CASE)
        self.assertEqual([t.id for t in tasks], ["t1", "t2"])
        self.assertNotIn("drop_clarify:1", flags)
        self.assertIn("真实案件咨询", llm.calls[0][0])

    def test_all_clarify_falls_back(self):
        only_clarify = [self.TASKS[1]]
        llm = RecordingLLM(only_clarify)
        tasks, flags = Planner(llm, prompts=Prompts()).plan("杀人犯法吗", mode=MODE_KNOWLEDGE)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].kind, "analysis")
        self.assertIn("drop_clarify:1", flags)


# --------------------------------------------------------------------- 端到端
class EndToEndTest(unittest.TestCase):
    def test_knowledge_run_has_no_checklist(self):
        llm = RecordingLLM(PlannerGateTest.TASKS)
        out = make_agent(llm).run("杀人犯法吗", session_id="k1")

        self.assertIn("consult:knowledge", out.flags)
        self.assertIn("drop_clarify:1", out.flags)
        text = llm.prompts()
        self.assertIn("科普提问", text)
        self.assertIn("不要输出「需要你补充」清单", text)
        self.assertIn("免责提示", out.answer)

    def test_case_run_keeps_collection(self):
        llm = RecordingLLM(PlannerGateTest.TASKS)
        out = make_agent(llm).run("我朋友昨天在酒吧被人打了，现在住院，对方想私了",
                                  session_id="c1")

        self.assertIn("consult:case", out.flags)
        self.assertNotIn("drop_clarify:1", out.flags)
        self.assertEqual(len(out.plan), 2)
        self.assertIn("真实案件咨询", llm.prompts())
        self.assertIn("紧接着追问", llm.prompts())


if __name__ == "__main__":
    unittest.main()
