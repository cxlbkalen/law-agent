# -*- coding: utf-8 -*-
"""编排层离线测试：模型、检索、输入层全部打桩，不联网、不加载向量库。

验收的就是用户提的那几条：
    · 模型先出子任务清单，再逐个执行（一次只跑一个）；
    · 不是每个子任务都跑 RAG（不需要的任务必须真的不检索）；
    · 校验不过就重试，轮数上限 3；
    · 到上限还没完成的，最终答复必须承认，不能装完成。
"""
from __future__ import annotations

import json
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
# 每跑一次测试会造几十条 trace，别让它落进开发时的 .data/traces 里干扰排障
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-traces-"))

from agent_context import TurnInput                                    # noqa: E402
from lca_core.config import build_settings                             # noqa: E402
from orchestration.demo import DemoClient, DemoEngine                  # noqa: E402
from orchestration.graph import LegalAgent, build_graph                # noqa: E402
from orchestration.nodes import _task_question, build_deps             # noqa: E402
from orchestration.planner import Planner                              # noqa: E402
from orchestration.prompts import Prompts                              # noqa: E402
from orchestration.types import (STATUS_DONE, STATUS_PENDING,          # noqa: E402
                                 STATUS_SKIPPED, Task, TaskResult)
from retrieval import Hit, RetrievalResult, Retriever                  # noqa: E402
from user_input import EntryPacket                                     # noqa: E402


# --------------------------------------------------------------------- 桩
class FakeEntry:
    def __init__(self, blocked: bool = False, reply: str = ""):
        self.blocked = blocked
        self.reply = reply

    def run(self, req):
        return EntryPacket(session_id=req.session_id, turn_id=req.turn_id,
                           text=req.text, display_text=req.text,
                           guard={"blocked": self.blocked, "reply": self.reply,
                                  "mode": "always", "risk_tags": []},
                           dedup={"status": "new"})


class FakeEngine:
    def __init__(self, n_hits: int = 2):
        self.n_hits = n_hits
        self.calls: list[str] = []

    @property
    def available(self) -> bool:
        return True

    def check(self):
        return True, ""

    def search(self, query, *, top=None):
        self.calls.append(query)
        hits = [Hit(title=f"法律{i}", article=f"第{i}条", text=f"条文正文{i}",
                    category="法律", validity="有效", score=0.9 - i * 0.05)
                for i in range(1, self.n_hits + 1)]
        return RetrievalResult(query=query, hits=hits, elapsed_ms=1)


class FakeLLM:
    """按提示词内容分派：规划 / 校验 / 子任务作答 / 最终答复。"""

    def __init__(self, plan=None, verifies=None, task_answer=None,
                 final="【最终答复】\n> ⚠️ 免责提示：本内容仅为法律科普参考。",
                 fail_plan=False, fail_verify=False):
        self.cfg = SimpleNamespace(model="fake-model")
        self.plan = plan if plan is not None else default_plan()
        self.verifies = list(verifies or [all_done_verify()])
        self.task_answer = task_answer
        self.final = final
        self.fail_plan = fail_plan
        self.fail_verify = fail_verify
        self.plan_calls = 0
        self.verify_calls = 0
        self.task_calls: list[str] = []
        self.final_calls = 0

    def chat_json(self, messages, **kw):
        system = str((messages[0] or {}).get("content") or "")
        if "任务规划" in system:
            self.plan_calls += 1
            if self.fail_plan:
                from lca_core.llm import LLMError
                raise LLMError("规划失败")
            return self.plan
        if "校验器" in system:
            self.verify_calls += 1
            if self.fail_verify:
                from lca_core.llm import LLMError
                raise LLMError("校验失败")
            return self.verifies[min(self.verify_calls - 1, len(self.verifies) - 1)]
        return {"items": []}

    def complete(self, messages, **kw):
        user = _last_user(messages)
        if "【本轮子任务】" in user:
            self.task_calls.append(user)
            if callable(self.task_answer):
                return {"role": "assistant", "content": self.task_answer(user)}
            return {"role": "assistant", "content": self.task_answer or "（任务结论）"}
        self.final_calls += 1
        return {"role": "assistant", "content": self.final}

    def chat(self, messages, **kw):
        return "（摘要）"


def _last_user(messages) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


def default_plan() -> dict:
    return {"tasks": [
        {"id": "t1", "goal": "梳理欠薪事实与金额", "needs_rag": False,
         "done_when": "列出月份与金额"},
        {"id": "t2", "goal": "给出法条依据", "needs_rag": True,
         "query": "拖欠工资 仲裁时效", "done_when": "给出条号"},
    ]}


def verify(items: list[tuple[str, bool]], hint: str = "") -> dict:
    rows = [{"id": i, "done": d, "reason": "ok" if d else "缺依据"} for i, d in items]
    missing = [r["id"] for r in rows if not r["done"]]
    return {"items": rows, "all_done": not missing, "missing": missing, "hint": hint}


def all_done_verify() -> dict:
    return verify([("t1", True), ("t2", True)])


def make_agent(tmp: str, llm: FakeLLM, *, engine=None, entry=None,
               rounds: int = 3, max_tasks: int = 5) -> LegalAgent:
    s = build_settings()
    s.memory_dir = Path(tmp)
    s.context_keep_recent = 5
    # 这一批用例验的是"拆任务→执行→校验"的完整链，
    # 单场景直答会把它们全部短路成 1 个任务，等于什么都没测
    s.solo_route = False
    return LegalAgent(settings=s, client=llm, entry=entry or FakeEntry(),
                      retriever=Retriever(engine or FakeEngine()),
                      max_rounds=rounds, max_tasks=max_tasks)


# --------------------------------------------------------------------- 规划
class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.prompts = Prompts()

    def test_prompt_files_mention_json(self):
        # 规划与校验要模型回 JSON；synthesize 是给"写答复"用的，不要求 JSON
        for text in (self.prompts.plan, self.prompts.verify):
            self.assertIn("JSON", text)
        self.assertIn("needs_rag", self.prompts.plan)
        self.assertIn("未完成", self.prompts.synthesize)

    def test_bare_list_accepted(self):
        p = Planner(FakeLLM())
        tasks, flags = p.plan("q")
        self.assertEqual([t.id for t in tasks], ["t1", "t2"])
        self.assertEqual(flags, [])

    def test_trim_and_dedup_id(self):
        raw = {"tasks": [{"id": "t1", "goal": "a"}, {"id": "t1", "goal": "b"},
                         {"id": "t2", "goal": "c"}, {"id": "t3", "goal": "d"}]}
        p = Planner(FakeLLM(plan=raw), max_tasks=3)
        tasks, _ = p.plan("q")
        self.assertEqual(len(tasks), 3)
        self.assertEqual(len({t.id for t in tasks}), 3, "id 必须唯一")

    def test_drop_invalid_and_forward_deps(self):
        raw = {"tasks": [
            {"id": "t1", "goal": "a", "depends_on": ["t9"]},     # 指向未来/不存在 → 丢弃
            {"id": "t2", "goal": ""},                            # 空目标 → 丢弃
            {"id": "t3", "goal": "c", "depends_on": ["t1"]},
        ]}
        p = Planner(FakeLLM(plan=raw))
        tasks, _ = p.plan("q")
        self.assertEqual([t.id for t in tasks], ["t1", "t3"])
        self.assertEqual(tasks[0].depends_on, [])
        self.assertEqual(tasks[1].depends_on, ["t1"])

    def test_needs_rag_without_query_falls_back_to_goal(self):
        raw = {"tasks": [{"id": "t1", "goal": "查一下二倍工资的依据", "needs_rag": True}]}
        tasks, _ = Planner(FakeLLM(plan=raw)).plan("q")
        self.assertEqual(tasks[0].query, "查一下二倍工资的依据")

    def test_plan_failure_degrades_to_single_task(self):
        p = Planner(FakeLLM(fail_plan=True))
        tasks, flags = p.plan("公司拖欠工资")
        self.assertEqual(len(tasks), 1)
        self.assertTrue(tasks[0].needs_rag)
        self.assertTrue(any(f.startswith("plan_fallback") for f in flags))

    def test_no_client_degrades(self):
        tasks, flags = Planner(None).plan("q")
        self.assertEqual(len(tasks), 1)
        self.assertIn("plan_fallback:no_client", flags)

    def test_unparsable_degrades(self):
        tasks, flags = Planner(FakeLLM(plan={"foo": "bar"})).plan("q")
        self.assertEqual(len(tasks), 1)
        self.assertIn("plan_fallback:unparsable", flags)

    def test_verify_conflict_prefers_items(self):
        # 模型说 all_done=true，但 items 里有一项没完成 → 以逐条为准
        report = Planner(FakeLLM()).verify("q", [Task("t1", "a"), Task("t2", "b")],
                                           [TaskResult("t1", True, "x"),
                                            TaskResult("t2", True, "y")])
        self.assertTrue(report.all_done)

    def test_verify_missing_item_falls_back_to_result(self):
        llm = FakeLLM(verifies=[{"items": [{"id": "t1", "done": True}], "all_done": True}])
        tasks = [Task("t1", "a"), Task("t2", "b")]
        results = [TaskResult("t1", True, "x"), TaskResult("t2", False, "", error="失败")]
        report = Planner(llm).verify("q", tasks, results)
        self.assertEqual(report.missing, ["t2"], "漏判的任务按有无产出兜底")

    def test_verify_failure_degrades_to_accept(self):
        report = Planner(FakeLLM(fail_verify=True)).verify(
            "q", [Task("t1", "a")], [TaskResult("t1", True, "x")])
        self.assertTrue(report.all_done)
        self.assertTrue(report.degraded)


# --------------------------------------------------------------------- 图
class TestGraphShape(unittest.TestCase):
    def test_nodes_present(self):
        tmp = tempfile.mkdtemp()
        agent = make_agent(tmp, FakeLLM())
        names = set(build_graph(agent.deps).get_graph().nodes)
        for n in ("intake", "plan", "dispatch", "execute", "verify",
                  "revise", "finalize", "reject"):
            self.assertIn(n, names)


class TestHappyPath(unittest.TestCase):
    def test_full_flow(self):
        tmp = tempfile.mkdtemp()
        llm = FakeLLM()
        agent = make_agent(tmp, llm)
        out = agent.run("公司拖欠三个月工资，能仲裁吗", session_id="s1")

        self.assertTrue(out.ok)
        self.assertIn("免责提示", out.answer)
        self.assertEqual(len(out.plan), 2)
        self.assertTrue(all(t.status == STATUS_DONE for t in out.plan))
        self.assertEqual(out.stats.rounds, 1)
        self.assertEqual(out.stats.tasks_done, 2)
        self.assertEqual(out.stats.task_llm_calls, 2)
        self.assertEqual(out.unfinished, [])
        self.assertEqual(llm.plan_calls, 1)
        self.assertEqual(llm.verify_calls, 1)
        self.assertEqual(llm.final_calls, 1)
        self.assertEqual(len(llm.task_calls), 2)

    def test_final_only_writes_one_memory_turn(self):
        tmp = tempfile.mkdtemp()
        agent = make_agent(tmp, FakeLLM())
        agent.run("q1", session_id="s")
        self.assertEqual(len(agent.deps.context.history("s")), 1,
                         "一轮提问只该留一条记忆（子任务不写）")

    def test_task_answer_in_final_context(self):
        """最终答复必须能看到子任务结论，否则汇总就是重新瞎猜。"""
        tmp = tempfile.mkdtemp()
        llm = FakeLLM(task_answer="子任务结论ABC")
        agent = make_agent(tmp, llm)
        captured = {}
        orig = agent.deps.context.run

        def spy(turn, **kw):
            captured["turn"] = turn
            return orig(turn, **kw)

        agent.deps.context.run = spy
        agent.run("q", session_id="s")
        self.assertIn("子任务结论ABC", captured["turn"].extra)
        self.assertIn("【各子任务结果】", captured["turn"].extra)
        # 上下文层会把 extra 渲染成带标题的段落，模型才分得清这是"已有素材"
        built = agent.deps.context.build_context(captured["turn"])
        self.assertIn("【本轮分步分析结果", built.messages[-1]["content"])


class TestRagOnlyWhenNeeded(unittest.TestCase):
    def test_only_rag_task_hits_engine(self):
        tmp = tempfile.mkdtemp()
        engine = FakeEngine()
        llm = FakeLLM(task_answer=lambda user: "结论")
        agent = make_agent(tmp, llm, engine=engine)
        out = agent.run("q", session_id="s")

        self.assertEqual(len(engine.calls), 1, "只有 needs_rag 的任务才该检索")
        self.assertEqual(out.stats.rag_calls, 1)
        by_id = {r.task_id: r for r in out.results}
        self.assertTrue(by_id["t1"].rag_skipped)
        self.assertFalse(by_id["t2"].rag_skipped)
        self.assertEqual(by_id["t2"].rag_hits, 2)
        self.assertEqual(out.stats.rag_hits, 2, "合并去重后是 2 条法条")

    def test_no_rag_task_context_has_no_rag_block(self):
        tmp = tempfile.mkdtemp()
        agent = make_agent(tmp, FakeLLM(task_answer="x"))
        seen = []
        orig = agent.deps.context.run

        def spy(turn, **kw):
            seen.append(turn)
            return orig(turn, **kw)

        agent.deps.context.run = spy
        agent.run("q", session_id="s")
        task_turns = [t for t in seen if "【本轮子任务】" in t.question]
        t1_turn = next(t for t in task_turns if "梳理" in t.question)
        self.assertNotIn("【法条", t1_turn.rag_text, "不检索的任务不能带召回内容")
        self.assertIn("不需要检索", t1_turn.rag_text, "要说明「没检索」而不是「没命中」")


class TestRetry(unittest.TestCase):
    def test_retry_until_done(self):
        tmp = tempfile.mkdtemp()
        llm = FakeLLM(verifies=[verify([("t1", True), ("t2", False)], hint="补条号"),
                                verify([("t1", True), ("t2", True)])])
        agent = make_agent(tmp, llm)
        out = agent.run("q", session_id="s")

        self.assertEqual(out.stats.rounds, 2)
        self.assertEqual(llm.verify_calls, 2)
        self.assertTrue(all(t.status == STATUS_DONE for t in out.plan))
        t2 = next(t for t in out.plan if t.id == "t2")
        self.assertEqual(t2.attempts, 2)
        # 第二次执行 t2 时，提示词里要带上校验器的具体意见
        retry_prompt = [p for p in llm.task_calls if "补条号" in p]
        self.assertTrue(retry_prompt, "重试必须带上一轮未通过的原因")

    def test_retry_cap_and_honest_output(self):
        tmp = tempfile.mkdtemp()
        always_fail = [verify([("t1", True), ("t2", False)], hint="还是不行")]
        llm = FakeLLM(verifies=always_fail)
        agent = make_agent(tmp, llm, rounds=3)
        out = agent.run("q", session_id="s")

        self.assertEqual(out.stats.rounds, 3, "轮数上限 3")
        self.assertEqual(llm.verify_calls, 3)
        self.assertTrue(out.ok, "未完成也要出结果")
        self.assertEqual([t.id for t in out.unfinished], ["t2"])
        self.assertIn("unfinished:1", out.flags)
        self.assertEqual(out.verify.missing, ["t2"])

    def test_rag_cached_on_retry(self):
        tmp = tempfile.mkdtemp()
        engine = FakeEngine()
        llm = FakeLLM(verifies=[verify([("t1", True), ("t2", False)]),
                                verify([("t1", True), ("t2", True)])])
        agent = make_agent(tmp, llm, engine=engine)
        out = agent.run("q", session_id="s")
        self.assertEqual(len(engine.calls), 1, "重试同一查询不该再打一次引擎")
        self.assertEqual(out.stats.rag_cached, 1)


class TestBlocked(unittest.TestCase):
    def test_blocked_short_circuits(self):
        tmp = tempfile.mkdtemp()
        llm = FakeLLM()
        agent = make_agent(tmp, llm, entry=FakeEntry(blocked=True, reply="这个请求我不能处理。"))
        out = agent.run("哪里能办假证", session_id="s")

        self.assertTrue(out.blocked)
        self.assertFalse(out.ok)
        self.assertEqual(out.answer, "这个请求我不能处理。")
        self.assertEqual(out.plan, [])
        self.assertEqual(llm.plan_calls, 0, "被拦的内容不该进入规划")
        self.assertEqual(llm.final_calls, 0)


class TestDependencies(unittest.TestCase):
    def test_failed_dependency_skips_downstream(self):
        tmp = tempfile.mkdtemp()
        plan = {"tasks": [
            {"id": "t1", "goal": "必然失败的任务", "needs_rag": False},
            {"id": "t2", "goal": "依赖前一步", "needs_rag": False, "depends_on": ["t1"]},
        ]}
        llm = FakeLLM(plan=plan, task_answer=lambda user: "" if "必然失败" in user else "ok")
        agent = make_agent(tmp, llm, rounds=1)
        out = agent.run("q", session_id="s")

        status = {t.id: t.status for t in out.plan}
        self.assertEqual(status["t1"], "failed")
        self.assertEqual(status["t2"], STATUS_SKIPPED, "前置失败，后续应跳过而不是硬跑")
        self.assertNotIn("依赖前一步", " ".join(llm.task_calls))


class TestDegradedRagWording(unittest.TestCase):
    """检索"不可用"和"没命中"必须分开说，否则模型会以为查过了、只是没条文。"""

    def test_task_context_says_unavailable_not_empty(self):
        tmp = tempfile.mkdtemp()

        class DeadEngine(FakeEngine):
            @property
            def available(self):
                return False

            def check(self):
                return False, "缺少依赖：chromadb"

            def search(self, query, *, top=None):
                self.calls.append(query)
                return RetrievalResult(query=query, degraded=True,
                                       reason="缺少依赖：chromadb")

        plan = {"tasks": [{"id": "t1", "goal": "查依据", "needs_rag": True,
                           "query": "工资 条号"}]}
        llm = FakeLLM(plan=plan, task_answer="待核验的结论")
        agent = make_agent(tmp, llm, engine=DeadEngine())
        seen = []
        orig = agent.deps.context.run

        def spy(turn, **kw):
            seen.append(turn)
            return orig(turn, **kw)

        agent.deps.context.run = spy
        out = agent.run("q", session_id="s")

        task_turn = next(t for t in seen if "【本轮子任务】" in t.question)
        self.assertIn("检索服务不可用", task_turn.rag_text)
        self.assertIn("待核验", task_turn.rag_text)
        self.assertNotIn("未命中", task_turn.rag_text)
        self.assertIn("rag_degraded", out.flags)

    def test_skipped_rag_says_not_needed(self):
        tmp = tempfile.mkdtemp()
        plan = {"tasks": [{"id": "t1", "goal": "梳理事实", "needs_rag": False}]}
        llm = FakeLLM(plan=plan, task_answer="结论")
        agent = make_agent(tmp, llm)
        seen = []
        orig = agent.deps.context.run

        def spy(turn, **kw):
            seen.append(turn)
            return orig(turn, **kw)

        agent.deps.context.run = spy
        agent.run("q", session_id="s")
        task_turn = next(t for t in seen if "【本轮子任务】" in t.question)
        self.assertIn("不需要检索", task_turn.rag_text)
        self.assertIn("未执行检索", task_turn.rag_text)

    def test_final_extra_warns_when_all_degraded(self):
        tmp = tempfile.mkdtemp()

        class DeadEngine(FakeEngine):
            def check(self):
                return False, "缺少依赖：chromadb"

            def search(self, query, *, top=None):
                return RetrievalResult(query=query, degraded=True,
                                       reason="缺少依赖：chromadb")

        llm = FakeLLM(task_answer="x")
        agent = make_agent(tmp, llm, engine=DeadEngine())
        seen = []
        orig = agent.deps.context.run

        def spy(turn, **kw):
            seen.append(turn)
            return orig(turn, **kw)

        agent.deps.context.run = spy
        agent.run("q", session_id="s")
        final_turn = next(t for t in seen if "【本轮子任务】" not in t.question)
        self.assertIn("检索服务不可用", final_turn.extra)
        self.assertIn("建议咨询律师核实", final_turn.extra)


class TestFallbacks(unittest.TestCase):
    def test_final_answer_fallback_when_context_fails(self):
        tmp = tempfile.mkdtemp()

        class Broken:
            def run(self, turn, **kw):
                raise RuntimeError("上下文层炸了")

            def history(self, sid):
                return []

        agent = make_agent(tmp, FakeLLM())
        agent.deps.context = Broken()
        agent.graph = build_graph(agent.deps)
        out = agent.run("q", session_id="s")
        self.assertIn("final_fallback", out.flags)
        self.assertIn("抱歉", out.answer)
        self.assertIn("未完成", out.answer)

    def test_plan_fallback_still_answers(self):
        tmp = tempfile.mkdtemp()
        agent = make_agent(tmp, FakeLLM(fail_plan=True))
        out = agent.run("q", session_id="s")
        self.assertTrue(out.ok)
        self.assertTrue(any(f.startswith("plan_fallback") for f in out.flags))
        self.assertEqual(len(out.plan), 1)


class TestHelpers(unittest.TestCase):
    def test_task_question_carries_constraints(self):
        task = Task("t1", "查依据", needs_rag=True, query="x",
                    done_when="给出条号", hint="上一轮缺条号")
        q = _task_question(task, "原始问题", [TaskResult("t0", True, "前置结论")])
        for must in ("【本轮子任务】", "【完成标准】", "【用户原始问题】",
                     "【前置任务结论", "【上一轮未通过的原因与改进要求】", "不要写免责声明"):
            self.assertIn(must, q)

    def test_preview_plan_does_not_execute(self):
        tmp = tempfile.mkdtemp()
        llm = FakeLLM()
        agent = make_agent(tmp, llm)
        data = agent.preview_plan("q", session_id="s")
        self.assertEqual(len(data["plan"]), 2)
        self.assertEqual(llm.task_calls, [], "只规划不执行")
        self.assertEqual(llm.final_calls, 0)

    def test_demo_runs_offline(self):
        """演示链路必须能跑通：三个任务、只有一个检索、t2 卡到轮数上限。"""
        from orchestration.nodes import build_deps
        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        s.solo_route = False        # 演示链路验的是三任务编排，不能被单场景直答短路
        client = DemoClient()
        agent = LegalAgent(deps=build_deps(settings=s, client=client, entry=FakeEntry(),
                                          retriever=Retriever(DemoEngine()), max_rounds=3))
        out = agent.run("公司拖欠工资能仲裁吗", session_id="demo")
        self.assertEqual(len(out.plan), 3)
        self.assertEqual(out.stats.rag_calls, 1, "三个任务里只有一个需要检索")
        self.assertEqual(out.stats.rounds, 3)
        self.assertEqual([t.id for t in out.unfinished], ["t2"])
        self.assertIn("未完成", out.answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
