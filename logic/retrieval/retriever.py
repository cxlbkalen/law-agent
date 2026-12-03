# -*- coding: utf-8 -*-
"""检索层门面：一个 search() 就够，其余（缓存、跳过、合并、统计）都在内部。

给编排层的契约只有两条：
    retriever.search(query, need=True)  →  RetrievalResult
    retriever.merge(results)            →  list[Hit]（跨任务去重）

`need=False` 是这一层的重点：plan-and-execute 里很多子任务是"梳理时间线"、
"问用户补充材料"，它们根本不需要法条。硬跑一遍 RAG 既慢又会往上下文里
灌无关法条，反而降低回答质量。所以"要不要检索"必须由任务自己声明。
"""
from __future__ import annotations

import inspect
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from lca_core.trace import span

from .engine import LawRAGEngine, NullEngine
from .query_enhance import enhance
from .types import Hit, RetrievalResult, merge_results


def _accepts_kw(fn, name: str) -> bool:
    """兼容旧引擎/测试桩：它们没有 allow_superseded 参数，别硬塞关键字。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return True
    return name in sig.parameters


class Retriever:
    def __init__(self, engine=None, *, top: int | None = None,
                 cache_size: int = 64, enhance_query: bool = True):
        self.top = int(top or os.environ.get("LCA_RAG_TOP") or 5)
        self.engine = engine if engine is not None else LawRAGEngine(top=self.top)
        self.cache_size = max(0, cache_size)
        # 查询增强开关：默认开，LCA_QUERY_ENHANCE=0 可关（A/B 对照用）
        self.enhance_query = enhance_query and os.environ.get(
            "LCA_QUERY_ENHANCE", "1") not in ("0", "false", "False")
        self._cache: dict[tuple[str, int], RetrievalResult] = {}
        self.last_plan = None          # 最近一次增强计划，供 trace 与排障读取
        # 预热会从线程池里并发检索，缓存与计数器都得加锁：
        # dict 的单项读写本身在 CPython 下是原子的，但"查—未命中—回填"这一串不是，
        # 两个线程同时查同一个词会重复打引擎，还会让 cache_hits 统不准。
        self._lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0
        self._warmed = False                 # 供 /api/status 观察预热是否成功

    # ------------------------------------------------------------------ 可用性
    @property
    def available(self) -> bool:
        return bool(getattr(self.engine, "available", False))

    def check(self) -> tuple[bool, str]:
        fn = getattr(self.engine, "check", None)
        return fn() if callable(fn) else (self.available, "")

    def warmup(self) -> bool:
        """服务启动时预热底层引擎，把一次性开销挪出首个用户请求。

        LawRAGEngine 首次构造 category 白名单掩码约 4 秒；本地索引冷加载更久。
        这些都在后台线程做，失败不能拖垮服务启动——真到查询时引擎会自己重试。
        """
        self._warmed = False
        fn = getattr(self.engine, "warmup", None)
        if not callable(fn):
            return False
        try:
            self._warmed = bool(fn())
        except Exception:                       # noqa: BLE001  预热失败不应阻断启动
            self._warmed = False
        return self._warmed

    @property
    def concurrent(self) -> bool:
        """引擎是否值得并发调。远程引擎声明 `concurrent = True`；本地默认否。"""
        return bool(getattr(self.engine, "concurrent", False))

    # ------------------------------------------------------------------ 检索
    def search(self, query: str, *, need: bool = True,
               top: int | None = None, region_hint: str = "") -> RetrievalResult:
        q = (query or "").strip()

        # 三种"没检索"的语义在 trace 里必须分开：跳过 / 降级 / 真没命中。
        # 混成一个「hits=0」就复现不了线上那次"模型凭记忆写法条"的事故。
        if not need:
            with span("search", "retrieval", query=q, need=False) as sp:
                sp.skip("本任务不需要法条依据")
            return RetrievalResult(query=query, skipped=True, reason="本任务不需要法条依据")

        if not q:
            with span("search", "retrieval", query="", need=True) as sp:
                sp.skip("任务未给出检索词")
            return RetrievalResult(query="", skipped=True, reason="任务未给出检索词")

        n = int(top or self.top)

        # ---- 查询增强：在缓存 key 之前，保证同样的增强结果复用同一条缓存 ----
        plan = None
        if self.enhance_query:
            plan = enhance(q, region_hint=region_hint)
            self.last_plan = plan
            if plan.expanded != q:
                with span("query_enhance", "retrieval", theme=plan.theme,
                          region=plan.region, expanded=plan.expanded) as sp:
                    sp.set(notes="; ".join(plan.notes))
            q_used = plan.expanded
        else:
            self.last_plan = None
            q_used = q

        key = (q_used, n, bool(plan and plan.allow_superseded),
               bool(plan and plan.mixed_time))
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            with span("search", "retrieval", query=q, top=n, cached=True) as sp:
                self.cache_hits += 1
                sp.set(hits=len(hit.hits), note="重试复用，未打引擎")
            return _copy(hit, cached=True)

        self.calls += 1
        t0 = time.perf_counter()
        with span("search", "retrieval", query=q, expanded=q_used, top=n,
                  engine=type(self.engine).__name__) as sp:
            try:
                # region 用参数传，不改引擎实例属性——预取并发时多个任务可能
                # 同时检索，改共享属性会串味（A 任务的地域过滤跑到 B 任务上）。
                historical = bool(plan and plan.allow_superseded)
                use_filters = (plan is not None and plan.region
                               and hasattr(self.engine, "search_with_filters"))
                fn = self.engine.search_with_filters if use_filters else self.engine.search
                supports_hist = _accepts_kw(fn, "allow_superseded")

                def call(text: str, allow: bool) -> RetrievalResult:
                    if not allow:
                        return (fn(text, top=n, region=plan.region)
                                if use_filters else fn(text, top=n))
                    if not supports_hist:
                        return (fn(text, top=n, region=plan.region)
                                if use_filters else fn(text, top=n))
                    return (fn(text, top=n, region=plan.region,
                               allow_superseded=True)
                            if use_filters
                            else fn(text, top=n, allow_superseded=True))

                if historical and plan.mixed_time and supports_hist:
                    # "2015 年当时如何、现在又如何"必须两路都召回。
                    # 只查历史会让现行《民法典》被已废止法挤光；只查现行
                    # 就是 rt-004 的时间穿越翻车。
                    res_hist = call(q_used, True)
                    cur_q = ((plan.original or q) + " 现行法律 当前规定").strip()
                    res_cur = call(cur_q, False)
                    self.calls += 1
                    res = _merge_time_results(res_hist, res_cur, n)
                else:
                    res = call(q_used, historical)
            except Exception as exc:      # noqa: BLE001
                # 引擎抛异常（库损坏、远程超时、依赖缺失）必须在这里兜住：
                # 检索是"锦上添花"的一步，让它把整轮问答打挂是本末倒置。
                # 兜成 degraded 之后，上层按既有的降级矩阵走——出口会老实说没依据。
                res = RetrievalResult(query=q, degraded=True,
                                      reason=f"{type(exc).__name__}: {exc}")
            if res.elapsed_ms <= 0:
                res.elapsed_ms = int((time.perf_counter() - t0) * 1000)
            sp.set(hits=len(res.hits), engine_ms=res.elapsed_ms)
            if res.degraded:
                sp.degrade(res.reason)
            elif not res.hits:
                sp.set(note="库中未命中")
        self._remember(key, res)
        return _copy(res)

    def can_exact_lookup(self) -> bool:
        fn = getattr(self.engine, "exact_lookup", None)
        return callable(fn)

    def exact_lookup(self, text: str):
        """强实体旁路：命中「法名 + 条号」时直接查 SQLite。

        返回 None 表示不是强实体（或引擎不支持），调用方应回落到正常链路。
        这是唯一一个**绕过查询增强、BM25、向量、Rerank 和 planner** 的入口。
        """
        from .exact import parse_strong_article
        strong = parse_strong_article(text)
        if strong is None or not self.can_exact_lookup():
            return None
        with span("exact_lookup", "retrieval", law=strong.law,
                  article=strong.number) as sp:
            self.calls += 1
            res = self.engine.exact_lookup(strong.law, strong.number, strong.label)
            sp.set(hits=len(res.hits), degraded=res.degraded,
                   engine_ms=res.elapsed_ms)
        return res

    def search_many(self, queries: list[tuple[str, bool]],
                    *, parallel: bool = False, region_hint: str = "") -> list[RetrievalResult]:
        """[(query, need), …] 批量检索。

        默认串行：**本地**检索（BM25 + 向量）是 CPU 密集，线程池在 GIL 下只会多切几次，
        实测反而慢。`parallel=True` 是给远程检索引擎准备的——那种场景每次调用都在等网络，
        并发才有意义。所以并发与否由调用方（引擎能力）决定，不在这里一刀切。
        """
        if not parallel or len(queries) < 2:
            return [self.search(q, need=need, region_hint=region_hint) for q, need in queries]
        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
            futures = [pool.submit(self.search, q, need=need, region_hint=region_hint) for q, need in queries]
            return [f.result() for f in futures]

    # ------------------------------------------------------------------ 合并
    @staticmethod
    def merge(results: list[RetrievalResult], *, max_hits: int = 0) -> list[Hit]:
        return merge_results(results, max_hits=max_hits)

    # ------------------------------------------------------------------ 缓存
    def _remember(self, key: tuple[str, int], res: RetrievalResult) -> None:
        if self.cache_size <= 0 or res.degraded:
            return          # 降级结果不缓存：下次可能就好了
        with self._lock:
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))       # 简单 FIFO，够用
            self._cache[key] = _copy(res)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    # ------------------------------------------------------------------ 统计
    def stats(self) -> dict:
        ok, why = self.check()
        return {
            "available": ok,
            "reason": why,
            "engine": type(self.engine).__name__,
            "top": self.top,
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "cached_queries": len(self._cache),
            "warmup": self._warmed,
        }


def _merge_time_results(hist: RetrievalResult, cur: RetrievalResult,
                        top: int) -> RetrievalResult:
    """把历史路与现行路合并，保证两段时间都有依据。"""
    if hist.degraded:
        return cur
    if cur.degraded:
        return hist
    cap_hist = max(1, top // 2)
    picked: list[Hit] = []
    seen: set[tuple[str, str]] = set()

    def take(items: list[Hit], limit: int) -> None:
        for h in items[:limit]:
            if len(picked) >= top:
                return
            key = (h.title, h.article or h.text[:40])
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)

    take(hist.hits, cap_hist)
    take(cur.hits, top - len(picked))
    take(hist.hits[cap_hist:], top - len(picked))
    take(cur.hits[top:], top - len(picked))
    return RetrievalResult(
        query=hist.query,
        hits=picked,
        filters=f"历史路[{hist.filters}] + 现行路[{cur.filters}]",
        trace=(["[历史路] " + x for x in hist.trace]
               + ["[现行路] " + x for x in cur.trace]),
        elapsed_ms=int(hist.elapsed_ms) + int(cur.elapsed_ms),
    )


def _copy(res: RetrievalResult, *, cached: bool = False) -> RetrievalResult:
    """拷贝一份再交出去：调用方改 hits 不能污染缓存。"""
    return RetrievalResult(query=res.query, hits=list(res.hits), degraded=res.degraded,
                           skipped=res.skipped, reason=res.reason,
                           elapsed_ms=0 if cached else res.elapsed_ms,
                           filters=res.filters, cached=cached, trace=list(res.trace))


def build_retriever(**kwargs) -> Retriever:
    """按环境变量装配：LCA_RAG_ENABLED=0 时用 NullEngine（完全不检索）。"""
    enabled = os.environ.get("LCA_RAG_ENABLED", "1") not in ("0", "false", "False")
    if not enabled:
        return Retriever(NullEngine(), **kwargs)
    return Retriever(LawRAGEngine(enabled=enabled), **kwargs)
