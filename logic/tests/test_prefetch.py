# -*- coding: utf-8 -*-
"""检索预取测试。

预取解决的是一个具体浪费：计划一出来，所有检索词就都已知了，却要等执行
逐个任务时才去查——3 个任务各 200ms，用户就白等 600ms。这里要验三件事：

1. 多个检索任务时预取真的发生了，且执行阶段命中缓存（不再打引擎）；
2. 只并发"值得并发"的引擎（本地引擎并发只会更慢，收益为负）；
3. 预取失败不影响主流程——执行阶段会重检，最坏情况是回到原来的串行。
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-prefetch-"))

from lca_core.config import build_settings                            # noqa: E402
from orchestration.graph import LegalAgent                            # noqa: E402
from orchestration.tests.test_orchestration import (FakeEntry, FakeLLM,  # noqa: E402
                                                    all_done_verify)
from retrieval import Hit, RetrievalResult, Retriever                 # noqa: E402


def two_rag_plan() -> dict:
    return {"tasks": [
        {"id": "t1", "goal": "梳理欠薪事实", "needs_rag": False,
         "done_when": "列出月份与金额"},
        {"id": "t2", "goal": "查劳动关系认定的依据", "needs_rag": True,
         "query": "劳动关系 认定 书面合同", "done_when": "给出条号"},
        {"id": "t3", "goal": "查仲裁时效的依据", "needs_rag": True,
         "query": "仲裁时效 起算", "done_when": "给出条号"},
    ]}


class SlowEngine:
    """记录每次调用起止，用来判断两次调用是否重叠（= 真的并发）。"""

    concurrent = False

    def __init__(self, delay: float = 0.02, fail: bool = False):
        self.delay = delay
        self.fail = fail
        self.spans: list[tuple[float, float]] = []
        self.lock = threading.Lock()

    @property
    def available(self) -> bool:
        return True

    def check(self):
        return True, ""

    def search(self, query, *, top=None):
        if self.fail:
            raise RuntimeError("引擎炸了")
        start = time.perf_counter()
        time.sleep(self.delay)
        with self.lock:
            self.spans.append((start, time.perf_counter()))
        return RetrievalResult(query=query, elapsed_ms=int(self.delay * 1000), hits=[
            Hit(title=f"法律-{query}", article="第一条", text="正文",
                category="法律", validity="有效", score=0.9)])


class RemoteEngine(SlowEngine):
    """远程引擎：调用在等网络，值得并发。"""

    concurrent = True


def agent(engine, *, prefetch: bool = True, plan=None):
    s = build_settings()
    s.memory_dir = Path(tempfile.mkdtemp())
    s.context_keep_recent = 5
    s.prefetch_rag = prefetch
    # 这些用例验的是"多任务预取"，必须走完整链；单场景直答会绕过预取
    s.solo_route = False
    llm = FakeLLM(plan=plan or two_rag_plan(), verifies=[all_done_verify()],
                  final="【最终答复】\n> ⚠️ 免责提示：仅供参考。")
    return LegalAgent(settings=s, client=llm, entry=FakeEntry(),
                      retriever=Retriever(engine), max_rounds=1)


class PrefetchTest(unittest.TestCase):
    def test_prefetch_happens_with_two_rag_tasks(self):
        engine = SlowEngine()
        out = agent(engine).run("公司欠薪能仲裁吗", session_id="pf1")
        self.assertTrue(any("预取检索" in t for t in out.trace), out.trace)
        self.assertEqual(len(engine.spans), 2, "两个检索词都应在预取阶段打一次引擎")
        self.assertEqual(out.stats.rag_calls, 2, "统计的是引擎真实调用次数")
        self.assertEqual(out.stats.rag_cached, 2, "执行阶段应全部命中缓存")

    def test_prefetch_skipped_when_disabled(self):
        engine = SlowEngine()
        out = agent(engine, prefetch=False).run("公司欠薪能仲裁吗", session_id="pf2")
        self.assertFalse(any("预取检索" in t for t in out.trace))
        self.assertEqual(out.stats.rag_cached, 0)

    def test_single_rag_task_does_not_prefetch(self):
        plan = {"tasks": [
            {"id": "t1", "goal": "梳理事实", "needs_rag": False, "done_when": "列出"},
            {"id": "t2", "goal": "查依据", "needs_rag": True,
             "query": "拖欠工资", "done_when": "给出条号"}]}
        engine = SlowEngine()
        out = agent(engine, plan=plan).run("公司欠薪能仲裁吗", session_id="pf3")
        self.assertFalse(any("预取检索" in t for t in out.trace),
                         "只有一个查询时并发没有意义")

    def test_local_engine_runs_serially(self):
        """本地引擎并发只会更慢：两次调用不该重叠。"""
        engine = SlowEngine(delay=0.03)
        Retriever(engine).search_many([("a", True), ("b", True)], parallel=False)
        self.assertEqual(len(engine.spans), 2)
        (s1, e1), (s2, e2) = engine.spans
        self.assertLessEqual(e1, s2 + 1e-6, "串行：第二次应在第一次结束后才开始")

    def test_remote_engine_runs_in_parallel(self):
        engine = RemoteEngine(delay=0.05)
        t0 = time.perf_counter()
        Retriever(engine).search_many([("a", True), ("b", True)], parallel=True)
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(engine.spans), 2)
        (s1, e1), (s2, e2) = engine.spans
        self.assertGreater(e1, s2, "并行：两个区间应该重叠")
        self.assertLess(elapsed, 0.1, "两次 50ms 的调用并发后应远小于 100ms")

    def test_concurrent_engine_is_used_by_prefetch(self):
        engine = RemoteEngine(delay=0.02)
        out = agent(engine).run("公司欠薪能仲裁吗", session_id="pf4")
        self.assertTrue(any("并发" in t for t in out.trace), out.trace)

    def test_engine_crash_degrades_instead_of_raising(self):
        """引擎炸了不能掀翻整轮：检索层要把它兜成 degraded，出口老实说没依据。"""
        engine = SlowEngine(fail=True)
        out = agent(engine).run("公司欠薪能仲裁吗", session_id="pf5")
        self.assertTrue(any("预取检索" in t for t in out.trace), out.trace)
        self.assertEqual(out.stats.tasks_done, 3, "任务照常完成（检索降级但流程不断）")
        degraded = [r for r in out.results if r.rag_degraded]
        self.assertTrue(degraded, "执行阶段的检索也应拿到 degraded 结果而不是异常")


if __name__ == "__main__":
    unittest.main(verbosity=2)
