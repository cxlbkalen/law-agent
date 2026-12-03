# -*- coding: utf-8 -*-
"""并发执行与规则校验的测试。

这两项优化的风险都很"安静"——出问题时不会报错：
    · 并发把结果合并顺序搞乱 → 答复里任务顺序变了，但没人会崩；
    · 工作线程丢了 trace 上下文 → span 静默消失，日志看着一切正常；
    · 规则校验判"完成"就收口 → 少了一次模型调用，也少了一次把关。
所以这里的测试重心不是"跑得快"，是"跑得快之后，该在的东西还在、该守的还守着"。
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]        # .../logic/orchestration
REPO = ROOT.parent
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-traces-"))

from lca_core import trace as T                                    # noqa: E402
from lca_core.config import build_settings                         # noqa: E402
from orchestration.debate.roles import CHALLENGER_TOKENS           # noqa: E402
from orchestration.graph import LegalAgent                         # noqa: E402
from orchestration.nodes import node_dispatch, reset_state         # noqa: E402
from orchestration.planner import Planner                          # noqa: E402
from orchestration.types import (STATUS_DONE, STATUS_PENDING,      # noqa: E402
                                 Task, TaskResult)
from retrieval import Hit, RetrievalResult, Retriever              # noqa: E402

from .test_orchestration import (FakeEngine, FakeEntry, FakeLLM,   # noqa: E402
                                 _last_user, all_done_verify, make_agent)


# --------------------------------------------------------------------- 桩
class PeakProbe:
    """记录同时有多少个模型调用在飞。串行执行时 peak 恒为 1。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def enter(self):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def leave(self):
        with self._lock:
            self.active -= 1


class PacedLLM(FakeLLM):
    """子任务按 goal 关键字睡不同时长，用来制造"后发先至"。"""

    def __init__(self, delays: dict[str, float], probe: PeakProbe | None = None, **kw):
        super().__init__(**kw)
        self.delays = delays
        self.probe = probe

    def complete(self, messages, **kw):
        user = _last_user(messages)
        if "【本轮子任务】" in user:
            delay = next((v for k, v in self.delays.items() if k in user), 0.0)
            if self.probe:
                self.probe.enter()
            try:
                time.sleep(delay)
            finally:
                if self.probe:
                    self.probe.leave()
        return super().complete(messages, **kw)


def three_task_plan(*, with_dep: bool = False) -> dict:
    tasks = [
        {"id": "t1", "goal": "梳理欠薪事实", "needs_rag": False, "done_when": "列出月份"},
        {"id": "t2", "goal": "给出法条依据", "needs_rag": True,
         "query": "拖欠工资 仲裁时效", "done_when": "给出条号"},
        {"id": "t3", "goal": "给出维权途径", "needs_rag": False, "done_when": "两条途径"},
    ]
    if with_dep:
        tasks[2]["depends_on"] = ["t1"]
    return {"tasks": tasks}


def verify_all(*ids: str) -> dict:
    rows = [{"id": i, "done": True, "reason": "ok"} for i in ids]
    return {"items": rows, "all_done": True, "missing": [], "hint": ""}


def build_state(tasks: list[Task]) -> dict:
    st = reset_state("q", session_id="p")
    st["plan"] = tasks
    return st


def deps_for(parallel: int, llm=None):
    from orchestration.nodes import build_deps
    s = build_settings()
    s.memory_dir = Path(tempfile.mkdtemp())
    s.task_parallel = parallel
    s.solo_route = False
    return build_deps(settings=s, client=llm or FakeLLM(), entry=FakeEntry(),
                      retriever=Retriever(FakeEngine()))


# --------------------------------------------------------------------- 派发
class TestDispatchBatch(unittest.TestCase):
    def test_independent_tasks_dispatched_together(self):
        deps = deps_for(3)
        st = build_state([Task(id="t1", goal="a"), Task(id="t2", goal="b"),
                          Task(id="t3", goal="c")])
        out = node_dispatch(st, deps)
        self.assertEqual(out["batch"], ["t1", "t2", "t3"])
        self.assertEqual(out["current"], "t1", "current 保留单任务语义")

    def test_limit_is_respected(self):
        deps = deps_for(2)
        st = build_state([Task(id=f"t{i}", goal="g") for i in range(1, 5)])
        out = node_dispatch(st, deps)
        self.assertEqual(out["batch"], ["t1", "t2"])

    def test_parallel_one_falls_back_to_serial(self):
        deps = deps_for(1)
        st = build_state([Task(id="t1", goal="a"), Task(id="t2", goal="b")])
        out = node_dispatch(st, deps)
        self.assertEqual(out["batch"], ["t1"], "并行度 1 时必须还是老行为")

    def test_dependent_task_waits_for_its_dep(self):
        """t3 依赖 t1，第一批不能带上 t3。"""
        deps = deps_for(3)
        st = build_state([Task(id="t1", goal="a"),
                          Task(id="t2", goal="b"),
                          Task(id="t3", goal="c", depends_on=["t1"])])
        out = node_dispatch(st, deps)
        self.assertEqual(out["batch"], ["t1", "t2"], "t3 的依赖还没完成")

    def test_finished_dep_releases_task_into_batch(self):
        deps = deps_for(3)
        st = build_state([Task(id="t1", goal="a", status=STATUS_DONE),
                          Task(id="t3", goal="c", depends_on=["t1"])])
        out = node_dispatch(st, deps)
        self.assertEqual(out["batch"], ["t3"])


# --------------------------------------------------------------------- 执行
class TestConcurrentExecution(unittest.TestCase):
    def _agent(self, llm, parallel: int, plan: dict, verifies=None):
        tmp = Path(tempfile.mkdtemp())
        s = build_settings()
        s.memory_dir = tmp
        s.solo_route = False        # 这批用例验并发/校验，必须走完整链
        s.task_parallel = parallel
        return LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                          retriever=Retriever(FakeEngine()), max_rounds=3,
                          max_tasks=5), plan

    def test_calls_really_overlap(self):
        """三个任务必须同时在飞。串行时 peak 恒为 1，这条就会失败。"""
        probe = PeakProbe()
        llm = PacedLLM({"梳理欠薪事实": 0.20, "给出法条依据": 0.20, "给出维权途径": 0.20},
                       probe=probe, plan=three_task_plan(),
                       verifies=[verify_all("t1", "t2", "t3")])
        agent, _ = self._agent(llm, 3, three_task_plan())
        out = agent.run("公司拖欠工资能仲裁吗", session_id="p")
        self.assertEqual(out.stats.tasks_done, 3)
        self.assertEqual(probe.peak, 3, f"实际并发度只有 {probe.peak}")

    def test_serial_when_parallel_is_one(self):
        probe = PeakProbe()
        llm = PacedLLM({"梳理欠薪事实": 0.05, "给出法条依据": 0.05, "给出维权途径": 0.05},
                       probe=probe, plan=three_task_plan(),
                       verifies=[verify_all("t1", "t2", "t3")])
        agent, _ = self._agent(llm, 1, three_task_plan())
        agent.run("公司拖欠工资能仲裁吗", session_id="p")
        self.assertEqual(probe.peak, 1, "并行度设 1 就不该有并发")

    def test_merge_order_follows_dispatch_not_finish(self):
        """t1 最慢，但结果必须排在第一位——合并顺序不能取决于谁先跑完。"""
        llm = PacedLLM({"梳理欠薪事实": 0.25, "给出法条依据": 0.02, "给出维权途径": 0.01},
                       plan=three_task_plan(),
                       verifies=[verify_all("t1", "t2", "t3")])
        agent, _ = self._agent(llm, 3, three_task_plan())
        out = agent.run("公司拖欠工资能仲裁吗", session_id="p")
        done_lines = [ln for ln in out.trace if "完成（" in ln]
        self.assertEqual([ln.split(" ")[0] for ln in done_lines], ["t1", "t2", "t3"])

    def test_trace_spans_survive_threads(self):
        """并发任务各自要有 task span，且都标了成功。丢 span 是静默故障。"""
        llm = PacedLLM({}, plan=three_task_plan(),
                       verifies=[verify_all("t1", "t2", "t3")])
        agent, _ = self._agent(llm, 3, three_task_plan())
        with T.turn(session_id="p", turn_id="p1", name="t") as tr:
            agent.run("公司拖欠工资能仲裁吗", session_id="p")
        spans = [e for e in tr.events
                 if e.stage == "orchestration" and e.name == "task"]
        self.assertEqual(len(spans), 3, f"只记到 {len(spans)} 个 task span")
        self.assertTrue(all(s.status == "ok" for s in spans))
        self.assertEqual({s.parent for s in spans}.__len__(), 1,
                         "三个任务应挂在同一个父 span 下")

    def test_output_independent_of_worker_count(self):
        """并行度不同，产出的任务结论顺序必须一致。"""
        def run(parallel: int) -> list[str]:
            llm = PacedLLM({"梳理欠薪事实": 0.05, "给出法条依据": 0.05},
                           plan=three_task_plan(),
                           verifies=[verify_all("t1", "t2", "t3")])
            agent, _ = self._agent(llm, parallel, three_task_plan())
            out = agent.run("公司拖欠工资能仲裁吗", session_id=f"p{parallel}")
            return [ln.split(" ")[0] for ln in out.trace if "完成（" in ln]
        self.assertEqual(run(1), run(3))


# --------------------------------------------------------------------- 校验
class TestVerifyAuto(unittest.TestCase):
    def _run(self, *answers: str, task_answer=None):
        plan = {"tasks": [{"id": f"t{i}", "goal": "分析", "needs_rag": False,
                           "done_when": "有结论"} for i in range(1, len(answers) + 1)]}
        if task_answer is None:
            seq = list(answers)
            task_answer = lambda _u, _s=iter(seq * 50): next(_s)   # noqa: E731
        llm = FakeLLM(plan=plan, verifies=[verify_all(*[f"t{i}" for i in
                                                       range(1, len(answers) + 1)])],
                      task_answer=task_answer)
        tmp = Path(tempfile.mkdtemp())
        s = build_settings()
        s.memory_dir = tmp
        s.solo_route = False        # 这批用例验并发/校验，必须走完整链
        return LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                          retriever=Retriever(FakeEngine()), max_rounds=3), llm

    def test_rules_pass_means_zero_verify_calls(self):
        agent, llm = self._run("这是一段足够长的分析结论文字，用于通过规则校验。")
        agent.run("q", session_id="v1")
        self.assertEqual(llm.verify_calls, 0, "规则判完成就不该再问模型")

    def test_no_verify_span_when_not_needed(self):
        agent, llm = self._run("这是一段足够长的分析结论文字，用于通过规则校验。")
        with T.turn(session_id="v2", turn_id="v2", name="t") as tr:
            agent.run("q", session_id="v2")
        vs = [e for e in tr.events if e.name == "verify"]
        self.assertEqual(len(vs), 1)
        self.assertEqual(vs[0].attrs.get("mode"), "auto")

    def test_self_admission_escalates_to_model(self):
        """答案自己写了"尚未核对"，规则必须判未完成并请模型复核。"""
        agent, llm = self._run("依据某条法律，具体条号尚未核对清时效的起算方式。")
        out = agent.run("q", session_id="v3")
        self.assertEqual(llm.verify_calls, 1, "自认未完成必须升级复核")
        self.assertIn("verify_escalated", out.flags)
        self.assertEqual(out.stats.rounds, 1, "模型复核说完成，就不该再重试")

    def test_model_mode_still_calls_every_round(self):
        tmp = Path(tempfile.mkdtemp())
        s = build_settings()
        s.memory_dir = tmp
        s.solo_route = False        # 这批用例验并发/校验，必须走完整链
        s.verify_mode = "model"
        llm = FakeLLM(plan={"tasks": [{"id": "t1", "goal": "分析", "needs_rag": False}]},
                      verifies=[verify_all("t1")],
                      task_answer="这是一段足够长的分析结论文字，用于通过规则校验。")
        agent = LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                           retriever=Retriever(FakeEngine()), max_rounds=3)
        agent.run("q", session_id="v4")
        self.assertEqual(llm.verify_calls, 1, "model 模式必须每次都问")


class TestRuleMarkers(unittest.TestCase):
    """规则里的"自认未完成"检测：抓该抓的，放过该放过的。"""

    def _rules(self, answer: str):
        p = Planner(None)
        task = Task(id="t1", goal="g", needs_rag=False)
        res = TaskResult(task_id="t1", ok=True, answer=answer)
        return p.verify_rules([task], [res])

    def test_self_admission_detected(self):
        for text in ("时效部分尚未核对清起算方式，其余已说明。",
                     "这一点无法确认，需要补充材料。",
                     "该问题未查清，先给一般结论。"):
            with self.subTest(text=text):
                self.assertFalse(self._rules(text).all_done, text)

    def test_pending_facts_are_not_incomplete(self):
        # "待确认"是留给用户补的事实项，属于正常写法，不能算没做完
        text = ("· 当事人：劳动者\n· 用工事实：按月计薪\n"
                "· 待确认：是否已离职、有无书面劳动合同")
        self.assertTrue(self._rules(text).all_done)

    def test_plain_answer_passes(self):
        self.assertTrue(self._rules("依据第五十条，工资应按月支付，不得无故拖欠。" * 2).all_done)


# --------------------------------------------------------------------- 辩论
class TestDebateBudget(unittest.TestCase):
    def test_challenger_budget_covers_truncation(self):
        # 实测被截断在 2000，提额后必须明显高于那个值
        self.assertGreaterEqual(CHALLENGER_TOKENS, 2800)

    def test_retry_defaults_off(self):
        self.assertFalse(build_settings().debate_retry_once_on_schema_error,
                         "重试默认关闭：失败多是预算截断，重试等于再付一次同样的钱")


class TestTruncationGuard(unittest.TestCase):
    """答复被 max_tokens 截断时必须看得见。"""

    def test_detects_hitting_the_cap(self):
        from orchestration.nodes import _looks_truncated
        self.assertTrue(_looks_truncated({"completion_tokens": 4096}, 4096))
        self.assertTrue(_looks_truncated({"completion_tokens": 4090}, 4096))

    def test_normal_answer_is_not_flagged(self):
        from orchestration.nodes import _looks_truncated
        self.assertFalse(_looks_truncated({"completion_tokens": 3863}, 4096))
        self.assertFalse(_looks_truncated({}, 4096))

    def test_no_limit_means_no_judgement(self):
        from orchestration.nodes import _looks_truncated
        self.assertFalse(_looks_truncated({"completion_tokens": 99999}, 0))

    def test_default_cap_leaves_room_for_long_verdicts(self):
        # 实测最终答复写到 5229 字时撞过 4096，默认值必须高于它
        self.assertGreaterEqual(build_settings().chat.max_tokens, 6144)


if __name__ == "__main__":
    unittest.main(verbosity=2)
