# -*- coding: utf-8 -*-
"""检索层离线测试：不加载向量库、不联网。

真实 LAW_RAG 依赖 chromadb + BGE + 900MB 向量索引，冷启动约 40 秒（加载索引），热查询约 10 秒，所以测试里一律用假引擎；
真正要验证的是"形状与降级"，不是检索质量（那是 LAW_RAG 自己的评测集管的）。
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]      # .../logic/retrieval
REPO = ROOT.parent                               # .../logic
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")

from retrieval.engine import LawRAGEngine, NullEngine                    # noqa: E402
from retrieval.retriever import Retriever                                # noqa: E402
from retrieval.types import (Hit, RetrievalResult, merge_results,        # noqa: E402
                             render_hits)


class FakeEngine:
    def __init__(self, hits=None, *, degraded=False, reason="", fail=False):
        self.hits = hits or []
        self.degraded = degraded
        self.reason = reason
        self.fail = fail
        self.calls: list[str] = []

    @property
    def available(self) -> bool:
        return not self.degraded

    def check(self):
        return (not self.degraded), self.reason

    def search(self, query, *, top=None):
        self.calls.append(query)
        if self.fail:
            raise RuntimeError("向量库挂了")
        return RetrievalResult(query=query, hits=list(self.hits),
                               degraded=self.degraded, reason=self.reason)


def hit(title="中华人民共和国劳动法", article="第五十条", text="工资应当以货币形式按月支付",
        score=0.9):
    return Hit(title=title, article=article, text=text, category="法律",
               publish_date="2018-12-29", validity="有效", score=score)


# --------------------------------------------------------------------- 契约
class TestHit(unittest.TestCase):
    def test_from_raw_normalizes(self):
        raw = {"title": "中华人民共和国民法典", "first_article": "第五百七十七条",
               "last_article": "第五百七十八条", "text": "当事人一方不履行合同义务…",
               "category": "法律", "validity": "有效", "_score": 0.83,
               "_routes": ["bm25", "dense"], "_article_hit": True, "chunk_id": "c1"}
        h = Hit.from_raw(raw)
        self.assertEqual(h.article, "第五百七十七条至第五百七十八条")
        self.assertEqual(h.score, 0.83)
        self.assertEqual(h.routes, ["bm25", "dense"])
        self.assertTrue(h.article_hit)
        self.assertEqual(h.cite, "《中华人民共和国民法典》第五百七十七条至第五百七十八条")

    def test_meta_line(self):
        h = hit()
        self.assertIn("法律", h.meta_line())
        self.assertIn("有效", h.meta_line())


class TestRender(unittest.TestCase):
    def test_to_text_contains_cite_and_body(self):
        res = RetrievalResult(query="q", hits=[hit(), hit("劳动合同法", "第八十二条",
                                                          "未签书面劳动合同…", 0.8)])
        text = res.to_text()
        self.assertIn("【法条1】《中华人民共和国劳动法》第五十条", text)
        self.assertIn("工资应当以货币形式按月支付", text)
        self.assertIn("【法条2】《劳动合同法》第八十二条", text)
        # 第一行必须是出处，模型才容易照着引用
        self.assertTrue(text.startswith("【法条1】《"))

    def test_empty_result_renders_empty(self):
        self.assertEqual(RetrievalResult(query="q").to_text(), "")

    def test_truncation(self):
        res = RetrievalResult(query="q", hits=[hit(text="法" * 5000)])
        text = res.to_text(max_chars=200)
        self.assertIn("已截断", text)
        self.assertLess(len(text), 400)

    def test_max_hits(self):
        res = RetrievalResult(query="q", hits=[hit(article=f"第{i}条") for i in range(5)])
        self.assertEqual(res.to_text(max_hits=2).count("【法条"), 2)

    def test_render_hits_offset(self):
        text = render_hits([hit()], start=3)
        self.assertTrue(text.startswith("【法条3】"))


class TestMerge(unittest.TestCase):
    def test_dedup_keeps_best_score(self):
        a = RetrievalResult(query="q1", hits=[hit(score=0.7)])
        b = RetrievalResult(query="q2", hits=[hit(score=0.95), hit("劳动合同法", "第八十二条",
                                                                  "…", 0.6)])
        merged = merge_results([a, b])
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].score, 0.95, "同一条法条应保留最高分那条")

    def test_skip_degraded_and_skipped(self):
        ok = RetrievalResult(query="q", hits=[hit()])
        bad = RetrievalResult(query="q2", hits=[hit("别的法", "第一条")], degraded=True)
        skipped = RetrievalResult(query="q3", hits=[hit("再一部", "第二条")], skipped=True)
        merged = merge_results([ok, bad, skipped])
        self.assertEqual(len(merged), 1)

    def test_max_hits(self):
        res = [RetrievalResult(query=str(i), hits=[hit(article=f"第{i}条", score=1 - i / 10)])
               for i in range(5)]
        self.assertEqual(len(merge_results(res, max_hits=3)), 3)


# --------------------------------------------------------------------- 门面
class TestRetriever(unittest.TestCase):
    def test_need_false_skips_engine(self):
        eng = FakeEngine([hit()])
        r = Retriever(eng)
        res = r.search("劳动仲裁时效", need=False)
        self.assertTrue(res.skipped)
        self.assertFalse(res.degraded, "跳过 ≠ 降级，两者必须区分")
        self.assertEqual(eng.calls, [], "不需要检索的任务不能触发引擎")

    def test_empty_query_skips(self):
        eng = FakeEngine([hit()])
        res = Retriever(eng).search("   ")
        self.assertTrue(res.skipped)
        self.assertEqual(eng.calls, [])

    def test_cache_hit(self):
        eng = FakeEngine([hit()])
        r = Retriever(eng)
        a = r.search("拖欠工资")
        b = r.search("拖欠工资")
        self.assertEqual(len(eng.calls), 1)
        self.assertFalse(a.cached)
        self.assertTrue(b.cached)
        self.assertEqual(r.stats()["cache_hits"], 1)
        self.assertEqual(len(b.hits), 1)

    def test_cache_not_polluted_by_caller(self):
        eng = FakeEngine([hit()])
        r = Retriever(eng)
        first = r.search("q")
        first.hits.clear()               # 调用方乱改结果
        second = r.search("q")
        self.assertEqual(len(second.hits), 1, "缓存应返回副本")

    def test_degraded_not_cached(self):
        eng = FakeEngine(degraded=True, reason="缺依赖")
        r = Retriever(eng)
        r.search("q")
        r.search("q")
        self.assertEqual(len(eng.calls), 2, "降级不缓存，下次可能就好了")

    def test_engine_exception_becomes_degraded(self):
        # 引擎抛异常（库损坏/远程超时）必须由门面兜成 degraded：
        # 检索是锦上添花的一步，把整轮问答打挂是本末倒置。
        eng = FakeEngine(fail=True)
        res = Retriever(eng).search("q")
        self.assertTrue(res.degraded)
        self.assertFalse(res.hits)
        self.assertIn("RuntimeError", res.reason)

    def test_null_engine(self):
        r = Retriever(NullEngine())
        res = r.search("q")
        self.assertTrue(res.skipped)
        self.assertFalse(r.available)

    def test_stats(self):
        r = Retriever(FakeEngine([hit()]))
        r.search("q")
        s = r.stats()
        self.assertTrue(s["available"])
        self.assertEqual(s["calls"], 1)
        self.assertEqual(s["engine"], "FakeEngine")


# --------------------------------------------------------------------- 预热
class TestWarmup(unittest.TestCase):
    def test_retriever_warmup_delegates_once(self):
        class WarmEngine(FakeEngine):
            def __init__(self):
                super().__init__([hit()])
                self.warm_calls = 0

            def warmup(self):
                self.warm_calls += 1
                return True

        eng = WarmEngine()
        r = Retriever(eng)
        self.assertTrue(r.warmup())
        self.assertEqual(eng.warm_calls, 1)
        self.assertTrue(r.stats()["warmup"], "状态页要能看到预热结果")

    def test_retriever_warmup_without_support_returns_false(self):
        r = Retriever(FakeEngine([hit()]))
        self.assertFalse(r.warmup())
        self.assertFalse(r.stats()["warmup"])

    def test_retriever_warmup_swallows_engine_error(self):
        class BoomEngine(FakeEngine):
            def warmup(self):
                raise RuntimeError("boom")

        r = Retriever(BoomEngine([hit()]))
        self.assertFalse(r.warmup(), "预热失败不能把服务启动拖挂")
        self.assertFalse(r.stats()["warmup"])

    def test_engine_warmup_returns_false_when_unavailable(self):
        eng = LawRAGEngine(rag_dir=tempfile.mkdtemp())
        self.assertFalse(eng.warmup())

    def test_engine_warmup_builds_national_mask(self):
        class FakeIndex:
            def __init__(self):
                self.calls: list = []

            def mask_for(self, f):
                self.calls.append(f)

        class FakeSearcher:
            def __init__(self):
                self.vindex = FakeIndex()

        eng = LawRAGEngine(rag_dir=tempfile.mkdtemp())
        eng._check = (True, "")                 # 跳过依赖检查，只验证掩码构造
        eng._searcher = FakeSearcher()
        fake_mod = SimpleNamespace(Filters=lambda **kw: SimpleNamespace(**kw))
        with patch.dict(sys.modules, {"hybrid_search": fake_mod}):
            self.assertTrue(eng.warmup())

        calls = eng._searcher.vindex.calls
        self.assertEqual(len(calls), 1, "必须提前构造一次全国法掩码")
        f = calls[0]
        self.assertEqual(tuple(f.categories), LawRAGEngine.NATIONAL_CATEGORIES)
        self.assertEqual(tuple(f.regions), (), "全国路不能带地域条件")
        self.assertEqual(f.validity, "有效")


# --------------------------------------------------------------------- 引擎降级
class TestEngineDegrade(unittest.TestCase):
    def test_missing_rag_dir(self):
        tmp = tempfile.mkdtemp()
        eng = LawRAGEngine(rag_dir=tmp)
        ok, why = eng.check()
        self.assertFalse(ok)
        self.assertIn("找不到 LAW_RAG", why)
        res = eng.search("劳动仲裁")
        self.assertTrue(res.degraded)
        self.assertIn("找不到 LAW_RAG", res.reason)

    def test_disabled(self):
        eng = LawRAGEngine(enabled=False)
        ok, why = eng.check()
        self.assertFalse(ok)
        self.assertIn("关闭", why)

    def test_empty_query(self):
        eng = LawRAGEngine(rag_dir=tempfile.mkdtemp())
        res = eng.search("  ")
        self.assertTrue(res.degraded)
        self.assertIn("检索词为空", res.reason)

    def test_check_is_cached(self):
        eng = LawRAGEngine(rag_dir=tempfile.mkdtemp())
        a = eng.check()
        b = eng.check()
        self.assertIs(a, b)

    def test_lazy_searcher_is_built_once_under_concurrency(self):
        """预取会并发打引擎：HybridSearcher 懒加载必须只构造一次。

        没锁的话 8 个线程会各自加载一遍 900MB 索引——先别提慢，内存就先爆了。
        """
        built: list[int] = []
        lock = threading.Lock()

        class FakeSearcher:
            def __init__(self):
                with lock:
                    built.append(1)
                time.sleep(0.02)          # 模拟冷启动，放大竞态窗口

        eng = LawRAGEngine(rag_dir=tempfile.mkdtemp(), enabled=False)
        with patch.dict(sys.modules, {"hybrid_search": SimpleNamespace(
                HybridSearcher=FakeSearcher)}):
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda _: eng._ensure_searcher(), range(8)))
        self.assertEqual(len(built), 1, "只能构造一次")
        self.assertTrue(all(r is results[0] for r in results), "所有线程拿到同一实例")

    def test_merge_is_order_independent(self):
        """并行汇总时结果到达顺序不确定：合并必须只依赖内容，不依赖到达顺序。"""
        h = lambda n: Hit(title="法", article=f"第{n}条", text="x", score=n / 10)
        a = RetrievalResult(query="a", hits=[h(3), h(1)])
        b = RetrievalResult(query="b", hits=[h(2), h(1)])
        self.assertEqual([x.article for x in merge_results([a, b])],
                         [x.article for x in merge_results([b, a])])


if __name__ == "__main__":
    unittest.main(verbosity=2)
