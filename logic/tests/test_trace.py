# -*- coding: utf-8 -*-
"""全链路 trace 的行为测试（离线，不联网）。

埋点最容易出的问题不是"没记"，而是"记错"和"记崩"：
    · 没 trace 时 `span()` 必须什么都不做（业务代码不该为观测付出代价）；
    · 嵌套的节点必须挂在正确的 parent 下（否则调用树是平的，等于没有）；
    · 正文默认不落盘（法律场景全是隐私），只看长度；
    · 落盘/目录不可写绝不能把一次答复搞崩。
锁住这几条，后面加节点就不用担心把 trace 弄散。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core import trace as T                        # noqa: E402
from lca_core.config import ModelConfig, build_settings  # noqa: E402
from lca_core.llm import ChatClient, LLMError          # noqa: E402


@contextmanager
def env(**kw):
    """临时改环境变量。埋点的开关是"每次调用时读"，所以不用 reload 模块。"""
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def bound(tr: T.Trace):
    token = T.bind(tr)
    try:
        yield tr
    finally:
        T.unbind(token)


# --------------------------------------------------------------- 打桩 HTTP
class StubResponse:
    def __init__(self, code: int, data: dict):
        self.status_code = code
        self._data = data
        self.text = json.dumps(data, ensure_ascii=False)

    def json(self):
        return self._data


class StubHTTP:
    def __init__(self, responses):
        self.responses = list(responses)

    def post(self, url, json=None):        # noqa: A002  与 httpx 签名一致
        r = self.responses.pop(0)
        return r if isinstance(r, StubResponse) else StubResponse(200, r)


def ok_reply(content="答案", *, usage=None):
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 20}}


def make_client(responses) -> ChatClient:
    cfg = ModelConfig(api_key="k", base_url="https://x/v1", model="deepseek-flash",
                      max_retries=0, timeout=5.0)
    return ChatClient(cfg, client=StubHTTP(responses))


# --------------------------------------------------------------------- 空壳
class TestNoTraceIsNoop(unittest.TestCase):
    """没有激活的 trace 时，所有埋点 API 都必须是空操作。"""

    def test_no_current_trace(self):
        self.assertIsNone(T.current())

    def test_span_returns_null_span(self):
        self.assertIs(T.span("x", "llm"), T.NULL_SPAN)
        with T.span("x", "llm") as sp:
            sp.set(prompt_tokens=1).fail("随便").degrade("随便").skip("随便")

    def test_event_does_not_raise(self):
        T.event("x", "llm", status="error", detail="没有 trace 也不该抛")

    def test_use_trace_with_unknown_id(self):
        with T.use_trace("tr_不存在") as tr:
            self.assertIsNone(tr)


# --------------------------------------------------------------------- 调用树
class TestSpanTree(unittest.TestCase):
    def test_parent_follows_nesting(self):
        tr = T.new_trace(turn_id="t1")
        with bound(tr):
            with T.span("a", "orchestration") as a:
                with T.span("b", "llm") as b:
                    with T.span("c", "tool"):
                        pass
        by = {e.name: e for e in tr.events}
        self.assertEqual(by["a"].parent, "")
        self.assertEqual(by["b"].parent, a.span_id)
        self.assertEqual(by["c"].parent, b.span_id)

    def test_sibling_spans_return_to_parent(self):
        tr = T.new_trace()
        with bound(tr):
            with T.span("a", "turn") as a:
                with T.span("x", "llm"):
                    pass
                with T.span("y", "llm"):
                    pass
        parents = {e.name: e.parent for e in tr.events}
        self.assertEqual(parents["x"], a.span_id)
        self.assertEqual(parents["y"], a.span_id)

    def test_tree_renders_hierarchy(self):
        tr = T.new_trace(name="legal_consult")
        with bound(tr):
            with T.span("a", "orchestration"):
                with T.span("b", "llm"):
                    pass
        text = tr.tree()
        self.assertIn("legal_consult", text)
        self.assertIn("orchestration.a", text)
        self.assertIn("└─", text)
        self.assertIn("llm.b", text)

    def test_nested_turn_reuses_outer_trace(self):
        """编排层调下层时用 turn() 包一层，不该另开一条 trace、也不该另写文件。"""
        with T.turn(turn_id="t1", save=False) as outer:
            with T.turn(turn_id="t2", save=False) as inner:
                self.assertIs(inner, outer)
        self.assertEqual(len([e for e in outer.events if e.stage == "turn"]), 2)


# --------------------------------------------------------------------- 正文
class TestTextClipping(unittest.TestCase):
    def test_text_only_keeps_length_by_default(self):
        tr = T.new_trace()
        with env(LCA_TRACE_TEXT=None):
            with bound(tr):
                with T.span("s", "llm", query="拖欠工资怎么办" * 5) as sp:
                    sp.set(answer="依据《劳动法》第五十条……" * 10)
        ev = tr.events[0]
        self.assertEqual(ev.attrs["query"], f"<{len('拖欠工资怎么办' * 5)}字>")
        self.assertTrue(ev.attrs["answer"].startswith("<"))
        self.assertNotIn("劳动法", ev.attrs["answer"])

    def test_text_limit_truncates(self):
        tr = T.new_trace()
        with env(LCA_TRACE_TEXT="6"):
            with bound(tr):
                with T.span("s", "llm", query="0123456789"):
                    pass
        self.assertTrue(tr.events[0].attrs["query"].startswith("012345"))
        self.assertIn("共10字", tr.events[0].attrs["query"])

    def test_non_text_attrs_are_kept(self):
        tr = T.new_trace()
        with bound(tr):
            with T.span("s", "llm", model="deepseek-flash", tools=3) as sp:
                sp.set(hits=2)
        self.assertEqual(tr.events[0].attrs["model"], "deepseek-flash")
        self.assertEqual(tr.events[0].attrs["tools"], 3)


# --------------------------------------------------------------------- 聚合
class TestSummary(unittest.TestCase):
    def _trace(self) -> T.Trace:
        tr = T.new_trace(turn_id="t1")
        with bound(tr):
            with T.span("complete", "llm") as sp:
                sp.set(prompt_tokens=100, completion_tokens=50,
                       reasoning_tokens=20, retries=1)
            with T.span("search", "retrieval") as sp:
                sp.set(hits=3)
            with T.span("search", "retrieval") as sp:
                sp.set(hits=2, cached=True)
            with T.span("search", "retrieval") as sp:
                sp.degrade("引擎不可用")
        return tr

    def test_llm_totals(self):
        s = self._trace().summary()
        self.assertEqual(s["llm"]["calls"], 1)
        self.assertEqual(s["llm"]["prompt_tokens"], 100)
        self.assertEqual(s["llm"]["completion_tokens"], 50)
        self.assertEqual(s["llm"]["reasoning_tokens"], 20)
        self.assertEqual(s["llm"]["retries"], 1)

    def test_retrieval_totals(self):
        r = self._trace().summary()["retrieval"]
        # 只有"真打引擎"才算一次检索：正常 1 次 + 降级 1 次；缓存复用单列
        self.assertEqual(r["calls"], 2)
        self.assertEqual(r["hits"], 3)
        self.assertEqual(r["cached"], 1)
        self.assertEqual(r["degraded"], 1)

    def test_skipped_search_is_not_a_call(self):
        tr = T.new_trace()
        with bound(tr):
            with T.span("search", "retrieval") as sp:
                sp.skip("本任务不需要法条依据")
        r = tr.summary()["retrieval"]
        self.assertEqual(r["calls"], 0)
        self.assertEqual(r["skipped"], 1)

    def test_stage_counts(self):
        s = self._trace().summary()["stages"]
        self.assertEqual(s["llm"]["count"], 1)
        self.assertEqual(s["retrieval"]["count"], 3)

    def test_cost_needs_prices(self):
        tr = self._trace()
        with env(LCA_PRICE_INPUT=None, LCA_PRICE_OUTPUT=None):
            self.assertEqual(tr.summary()["cost"], {})
        with env(LCA_PRICE_INPUT="2", LCA_PRICE_OUTPUT="8", LCA_PRICE_CURRENCY="CNY"):
            cost = tr.summary()["cost"]
            self.assertAlmostEqual(cost["input"], 100 / 1_000_000 * 2, places=8)
            self.assertAlmostEqual(cost["output"], 50 / 1_000_000 * 8, places=8)
            self.assertEqual(cost["currency"], "CNY")

    def test_errors_collected(self):
        tr = T.new_trace()
        with bound(tr):
            with T.span("invoke", "tool") as sp:
                sp.fail("工具超时")
        s = tr.summary()
        self.assertEqual(s["stages"]["tool"]["errors"], 1)
        self.assertIn("工具超时", s["errors"][0])


# --------------------------------------------------------------------- 落盘
class TestSave(unittest.TestCase):
    def test_save_then_reload(self):
        tmp = tempfile.mkdtemp()
        tr = T.new_trace(turn_id="t1")
        with bound(tr):
            with T.span("a", "turn"):
                with T.span("b", "llm") as sp:
                    sp.set(prompt_tokens=10, completion_tokens=20, reasoning_tokens=5)
        path = tr.save(tmp)

        self.assertTrue(Path(path).exists())
        rows = (Path(tmp) / "index.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(rows), 1)
        head = json.loads(rows[0])
        self.assertEqual(head["trace_id"], tr.trace_id)
        self.assertEqual(head["llm_calls"], 1)
        self.assertEqual(head["tokens"], 30)

        data = T._load(Path(tmp), tr.trace_id)
        self.assertEqual(len(data["events"]), 2)

    def test_save_failure_is_swallowed(self):
        """目录不可写（这里用一个普通文件顶替目录）时只能返回空串，不能抛。"""
        tmp = tempfile.mkdtemp()
        blocker = Path(tmp) / "not-a-dir"
        blocker.write_text("x", encoding="utf-8")
        tr = T.new_trace()
        self.assertEqual(tr.save(blocker), "")

    def test_disabled_writes_nothing(self):
        tmp = tempfile.mkdtemp()
        with env(LCA_TRACE="0"):
            with T.turn(turn_id="t1", directory=tmp):
                pass
        self.assertEqual(list(Path(tmp).glob("**/*.jsonl")), [])

    def test_custom_dir_env(self):
        tmp = tempfile.mkdtemp()
        with env(LCA_TRACE_DIR=tmp):
            self.assertEqual(str(T.trace_dir()), tmp)
            with T.turn(session_id="s1", turn_id="t1"):
                with T.span("x", "llm"):
                    pass
        self.assertEqual(len(list(Path(tmp).glob("*/*.jsonl"))), 1)

    def test_clean_removes_old_and_fixes_index(self):
        tmp = Path(tempfile.mkdtemp())
        old = tmp / "2020-01-01"
        old.mkdir()
        (old / "tr_old.jsonl").write_text('{"stage": "turn"}\n', encoding="utf-8")
        (tmp / "index.jsonl").write_text(
            json.dumps({"trace_id": "tr_old", "started": "2020-01-01T00:00:00"}) + "\n",
            encoding="utf-8")

        tr = T.new_trace()
        with bound(tr):
            with T.span("a", "turn"):
                pass
        tr.save(tmp)

        removed, kept = T._cleanup(tmp, days=1)
        self.assertEqual(removed, 1)
        self.assertEqual(kept, 1)
        self.assertFalse((old / "tr_old.jsonl").exists())
        rows = T._read_index(tmp, limit=100)
        self.assertEqual([r["trace_id"] for r in rows], [tr.trace_id])


# --------------------------------------------------------------------- 重绑
class TestUseTrace(unittest.TestCase):
    def test_recovers_trace_by_id(self):
        """LangGraph 换线程跑节点时 contextvar 会丢，要靠 id 捞回来。"""
        with T.turn(turn_id="t1", save=False) as outer:
            pass
        self.assertIsNone(T.current())
        with T.use_trace(outer.trace_id) as tr:
            self.assertIs(tr, outer)
            with T.span("late", "llm"):
                pass
        self.assertEqual(outer.events[-1].name, "late")

    def test_keeps_parent_span(self):
        """重绑不能把当前 span 清掉，否则每个节点都会变成根节点。"""
        with T.turn(turn_id="t1", save=False) as tr:
            with T.span("outer", "orchestration") as o:
                with T.use_trace(tr.trace_id):
                    with T.span("inner", "llm"):
                        pass
        by = {e.name: e for e in tr.events}
        self.assertEqual(by["inner"].parent, o.span_id)

    def test_registry_is_bounded(self):
        old = T._REG_LIMIT
        T._REG_LIMIT = 3
        # bind() 会改 ContextVar。这里连续绑 5 个才测得到 FIFO，
        # 但退出时必须把调用方的 trace 上下文原样还回去，否则后续测试的
        # turn() 会误以为"已经在一轮里"，悄悄复用这条被污染的 trace。
        before = T.bind(None)
        try:
            for _ in range(5):
                T.bind(T.new_trace())
            self.assertLessEqual(len(T._REGISTRY), 3)
        finally:
            T.unbind(before)
            T._REG_LIMIT = old
            T._REGISTRY.clear()


# --------------------------------------------------------------------- 模型
class TestLLMSpan(unittest.TestCase):
    def test_complete_records_tokens(self):
        client = make_client([ok_reply()])
        tr = T.new_trace()
        with bound(tr):
            client.complete([{"role": "user", "content": "hi"}])
        ev = [e for e in tr.events if e.stage == "llm"][0]
        self.assertEqual(ev.name, "complete")
        self.assertEqual(ev.attrs["prompt_tokens"], 10)
        self.assertEqual(ev.attrs["completion_tokens"], 20)
        self.assertEqual(ev.attrs["model"], "deepseek-flash")

    def test_failed_call_marks_error(self):
        client = make_client([StubResponse(400, {"error": {"message": "bad"}})])
        tr = T.new_trace()
        with bound(tr):
            with self.assertRaises(LLMError):
                client.complete([{"role": "user", "content": "hi"}])
        ev = tr.events[0]
        self.assertEqual(ev.status, "error")
        self.assertIn("HTTP 400", ev.error)

    def test_reasoning_tokens_from_details(self):
        client = make_client([ok_reply(content="答", usage={
            "prompt_tokens": 5, "completion_tokens": 80,
            "completion_tokens_details": {"reasoning_tokens": 60}})])
        tr = T.new_trace()
        with bound(tr):
            client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(tr.events[0].attrs["reasoning_tokens"], 60)


# --------------------------------------------------------------------- 检索
class TestRetrievalSpan(unittest.TestCase):
    def _retriever(self):
        from retrieval import Retriever

        class Engine:
            available = True

            def check(self):
                return True, ""

            def search(self, query, top=6):
                from retrieval.types import Hit, RetrievalResult
                return RetrievalResult(query=query, hits=[
                    Hit(title="劳动法", article="第五十条", text="工资应当按月支付", score=0.9)],
                    elapsed_ms=3)

        return Retriever(Engine())

    def test_three_states_are_distinguishable(self):
        r = self._retriever()
        tr = T.new_trace()
        with bound(tr):
            r.search("拖欠工资", need=False)      # 跳过
            r.search("拖欠工资", need=True)       # 命中
            r.search("拖欠工资", need=True)       # 缓存复用
        # 查询增强自己也会打一条 retrieval span，按名字筛而不是按下标——
        # 否则在增强开关打开时索引会整体后移，测试假失败。
        ev = [e for e in tr.events if e.stage == "retrieval" and e.name == "search"]
        self.assertEqual(ev[0].status, "skipped")
        self.assertEqual(ev[1].attrs["hits"], 1)
        self.assertEqual(ev[2].attrs["cached"], True)
        summary = tr.summary()["retrieval"]
        self.assertEqual(summary["calls"], 1)        # 只算真打引擎的那次
        self.assertEqual(summary["skipped"], 1)      # "不需要"不算检索
        self.assertEqual(summary["cached"], 1)       # 复用也不算新检索


# --------------------------------------------------------------------- 编排
class TestOrchestrationTrace(unittest.TestCase):
    def test_one_turn_one_trace(self):
        """一次 run 只落一个 trace 文件，且 turn_id 全链路一致。"""
        from orchestration.demo import DemoEngine, DemoClient
        from orchestration.graph import LegalAgent
        from retrieval import Retriever

        tmp = tempfile.mkdtemp()
        settings = build_settings()
        settings.memory_dir = Path(tmp) / "memory"
        # 这条验的是完整链的 span 结构（plan→execute→verify→finalize），
        # 单场景直答只有 solo 一段，会少一半节点
        settings.solo_route = False
        with env(LCA_TRACE_DIR=str(Path(tmp) / "traces")):
            agent = LegalAgent(settings=settings, client=DemoClient(),
                               retriever=Retriever(DemoEngine()), max_rounds=2)
            out = agent.run("公司拖欠三个月工资能仲裁吗", session_id="s-trace")

            self.assertTrue(out.trace_id.startswith("tr_"))
            self.assertEqual(out.trace_id, out.to_dict()["trace_id"])
            tr = T.trace_of(out.trace_id)
            self.assertIsNotNone(tr)
            self.assertEqual(tr.turn_id, out.turn_id)

            names = [e.name for e in tr.events]
            for expected in ("intake", "plan", "dispatch", "task", "verify", "finalize"):
                self.assertIn(expected, names)
            self.assertTrue(any(e.stage == "retrieval" for e in tr.events))
            self.assertGreaterEqual(len([e for e in tr.events if e.name == "task"]), 1)

            files = list((Path(tmp) / "traces").glob("*/*.jsonl"))
            self.assertEqual(len(files), 1, f"应当只有一轮一个文件，实际 {files}")

    def test_summary_matches_flow_stats(self):
        """trace 的账必须和业务统计对得上，否则排障时两套数字会互相打脸。"""
        from orchestration.demo import DemoEngine, DemoClient
        from orchestration.graph import LegalAgent
        from retrieval import Retriever

        tmp = tempfile.mkdtemp()
        settings = build_settings()
        settings.memory_dir = Path(tmp) / "memory"
        with env(LCA_TRACE_DIR=str(Path(tmp) / "traces")):
            agent = LegalAgent(settings=settings, client=DemoClient(),
                               retriever=Retriever(DemoEngine()), max_rounds=3)
            out = agent.run("公司拖欠三个月工资能仲裁吗", session_id="s-stats")
            rag = T.trace_of(out.trace_id).summary()["retrieval"]

        self.assertEqual(rag["calls"], out.stats.rag_calls)
        self.assertEqual(rag["cached"], out.stats.rag_cached)
        self.assertEqual(rag["hits"], out.stats.rag_hits)


if __name__ == "__main__":
    unittest.main(verbosity=2)
