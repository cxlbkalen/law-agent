# -*- coding: utf-8 -*-
"""检索引擎：把 LAW_RAG 的混合检索接到本层。

LAW_RAG 是别人写好的完整系统（BM25 + 稠密双路召回 → 动态 RRF → 重排），
这里**不重写、不改进**，只做三件事：

    1. 路径与依赖的适配：把 LAW_RAG/search 挂到 sys.path，惰性 import；
    2. 结果归一：它的 hit（`_score`/`_routes` 这种私有字段）→ 本层 Hit；
    3. 可预期的降级：缺 chromadb / 缺模型 / 库被删时返回 degraded，
       而不是抛异常把整条链路打断。

为什么用惰性 import：默认解释器里没有 chromadb / sentence_transformers / 900MB 向量索引，
模块一 import 就炸的话，整个 agent 连"不检索也能答"的降级路径都跑不起来。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

from .types import Hit, RetrievalResult

# 默认用与 logic 同级的 LAW_RAG：logic 与 LAW_RAG 同在 LCA 根目录（如 D:\LCA）下。
# parents[2] 即 LCA 根目录，再下一层就是 LAW_RAG；可用 LCA_RAG_DIR 覆盖。
DEFAULT_RAG_DIR = Path(
    os.environ.get("LCA_RAG_DIR")
    or (Path(__file__).resolve().parents[2] / "LAW_RAG")
)

# 判断"能不能真的检索"所需要的依赖（缺一个就不用试了）
import threading

_REQUIRED_MODULES = ("chromadb", "sentence_transformers", "torch", "jieba")


class LawRAGEngine:
    """LAW_RAG 的薄适配器。一个实例内部缓存 searcher，模型只加载一次。"""

    def __init__(self, rag_dir: str | Path | None = None, *, top: int = 5,
                 categories: tuple[str, ...] = (), region: str = "",
                 allow_superseded: bool = False, enabled: bool = True):
        self.rag_dir = Path(rag_dir or os.environ.get("LCA_RAG_DIR") or DEFAULT_RAG_DIR)
        self.top = top
        self.categories = list(categories)
        self.region = region
        self.allow_superseded = allow_superseded
        self.enabled = enabled
        self._searcher = None
        self._check: tuple[bool, str] | None = None
        self._indexes_ready = False
        # 预取会让多个线程同时打进来。HybridSearcher 构造时会加载模型，
        # 没锁就会重复加载两份（慢且吃内存）。双重检查锁只让第一个线程加载。
        self._searcher_lock = threading.Lock()

    # ------------------------------------------------------------------ 可用性
    @property
    def search_dir(self) -> Path:
        return self.rag_dir / "search"

    @property
    def sqlite_path(self) -> Path:
        return self.rag_dir / "LAW_database" / "law.db"

    def _ensure_meta_indexes(self) -> None:
        """给元数据过滤补 B-Tree 索引。

        这不是改语料，也不会影响 embedding；只是让
        `WHERE validity=? / title=? / region LIKE ?` 不必在 45 万行上扫。
        幂等，失败只影响性能，不影响正确性。
        """
        if self._indexes_ready:
            return
        try:
            import sqlite3
            con = sqlite3.connect(str(self.sqlite_path), timeout=30)
            try:
                con.execute("CREATE INDEX IF NOT EXISTS idx_docs_validity ON documents(validity)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_docs_title ON documents(title)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_docs_region ON documents(region)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_art_no ON chunks(first_no, last_no)")
                con.commit()
                self._indexes_ready = True
            finally:
                con.close()
        except Exception:      # noqa: BLE001  索引建不上就退回原查询，不阻断检索
            pass

    def exact_lookup(self, law: str, number: int, label: str = "") -> RetrievalResult:
        """法名 + 条号直查。只打一次 SQLite，绝不加载向量或 Rerank 模型。"""
        law = (law or "").strip()
        label = (label or f"第{number}条").strip()
        t0 = time.perf_counter()
        if not law or int(number or 0) <= 0:
            return RetrievalResult(query=label, degraded=True, reason="强实体解析失败")
        p = self.sqlite_path
        if not p.exists():
            return RetrievalResult(query=label, degraded=True, reason=f"找不到法规库：{p}")
        self._ensure_meta_indexes()
        try:
            import sqlite3
            con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=30)
            con.row_factory = sqlite3.Row
            rows = con.execute(
                """
                SELECT c.chunk_id, c.first_article, c.first_no, c.last_article,
                       c.last_no, c.text, d.doc_id, d.title, d.category,
                       d.region, d.publish_date, d.validity
                FROM chunks c JOIN documents d USING (doc_id)
                WHERE (d.title = ? OR d.title LIKE ? OR d.title LIKE ?)
                  AND c.first_no IS NOT NULL AND c.last_no IS NOT NULL
                  AND c.first_no <= ? AND c.last_no >= ?
                ORDER BY CASE WHEN d.title = ? THEN 0 ELSE 1 END,
                         LENGTH(d.title),
                         CASE d.validity WHEN '有效' THEN 0 ELSE 1 END,
                         (c.last_no - c.first_no), c.chunk_index
                LIMIT 3
                """,
                (law, law + "（%", law + "(%", int(number), int(number), law)).fetchall()
            con.close()
        except Exception as exc:      # noqa: BLE001
            return RetrievalResult(
                query=label, degraded=True,
                reason=f"精确条文查询失败：{type(exc).__name__}: {exc}",
                elapsed_ms=int((time.perf_counter() - t0) * 1000))
        if not rows:
            return RetrievalResult(
                query=label, hits=[], reason="精确条文未命中",
                elapsed_ms=int((time.perf_counter() - t0) * 1000))

        from retrieval.exact import slice_article
        hits: list[Hit] = []
        seen: set[str] = set()
        for r in rows:
            body = slice_article(r["text"], label)
            if not body:
                continue
            key = (r["title"], label)
            if key in seen:
                continue
            seen.add(key)
            hits.append(Hit(
                title=r["title"], article=label, text=body,
                category=r["category"] or "", region=r["region"] or "",
                publish_date=r["publish_date"] or "", validity=r["validity"] or "",
                score=1.0, chunk_id=r["chunk_id"] or "", doc_id=r["doc_id"] or "",
                routes=["exact_sql"], article_hit=True))
        return RetrievalResult(
            query=label, hits=hits[:1],
            filters=f"精确SQL title={law} article={number}",
            trace=[f"强实体旁路：直接命中《{law}》{label}，未走 BM25/向量/Rerank"],
            elapsed_ms=int((time.perf_counter() - t0) * 1000))

    def check(self) -> tuple[bool, str]:
        """能不能检索。结果缓存：这是确定性判断，不必每次重算。"""
        if self._check is not None:
            return self._check
        if not self.enabled:
            self._check = (False, "检索已关闭（LCA_RAG_ENABLED=0）")
            return self._check
        if not (self.search_dir / "hybrid_search.py").exists():
            self._check = (False, f"找不到 LAW_RAG：{self.search_dir}")
            return self._check
        missing = [m for m in _REQUIRED_MODULES if importlib.util.find_spec(m) is None]
        if missing:
            self._check = (False, "缺少依赖：" + "、".join(missing))
            return self._check
        self._check = (True, "")
        return self._check

    @property
    def available(self) -> bool:
        return self.check()[0]

    # ------------------------------------------------------------------ 检索
    def _ensure_searcher(self):
        if self._searcher is not None:              # 快路径，绝大多数调用都在这返回
            return self._searcher
        with self._searcher_lock:
            if self._searcher is not None:          # 双重检查：等锁期间别人可能已建好
                return self._searcher
            p = str(self.search_dir)
            if p not in sys.path:
                sys.path.insert(0, p)
            from hybrid_search import HybridSearcher      # noqa: PLC0415  惰性
            self._searcher = HybridSearcher()
            return self._searcher

    # ------------------------------------------------------------------ 预热
    NATIONAL_CATEGORIES = ("法律", "行政法规", "司法解释", "指导性案例", "宪法", "监察法规")

    def warmup(self) -> bool:
        """提前构造"全国性法律"的向量掩码。

        不预热的话，第一个用户请求要现场算 mask_for(白名单)，实测约 4 秒；
        之后同一条件命中 LAW_RAG 的 _mask_cache，0ms。把这笔一次性开销
        挪到服务启动阶段，用户无感。索引本身也会在这里加载。
        返回是否预热成功；失败不影响检索（首次调用会自己再试）。
        """
        ok, why = self.check()
        if not ok:
            return False
        self._ensure_meta_indexes()
        try:
            searcher = self._ensure_searcher()
            from hybrid_search import Filters      # noqa: PLC0415
            f = Filters(validity="" if self.allow_superseded else "有效",
                        categories=list(self.NATIONAL_CATEGORIES), regions=[])
            idx = getattr(searcher, "vindex", None)
            if idx is not None:
                warm = getattr(idx, "warm_meta", None)
                if callable(warm):
                    warm()                     # sidecar 标量倒排（首次约 3s）
                idx.mask_for(f)                # 原来的 category 布尔掩码
            return True
        except Exception:                           # noqa: BLE001  预热失败不该拖垮启动
            return False

    def search(self, query: str, *, top: int | None = None,
               allow_superseded: bool | None = None) -> RetrievalResult:
        return self.search_with_filters(query, top=top,
                                        allow_superseded=allow_superseded)

    def search_with_filters(self, query: str, *, top: int | None = None,
                            region: str = "", categories=(),
                            allow_superseded: bool | None = None) -> RetrievalResult:
        """带元数据过滤的检索。region='全国' 时只放行 region 为空的国家级法规。

        为什么不改 self.region：预取阶段多个任务可能并发检索，改共享实例属性
        会让 A 任务的地域过滤串到 B 任务上。过滤条件只在本次调用里构造。
        """
        query = (query or "").strip()
        t0 = time.perf_counter()
        if not query:
            return RetrievalResult(query="", degraded=True, reason="检索词为空")
        ok, why = self.check()
        if not ok:
            return RetrievalResult(query=query, degraded=True, reason=why,
                                   elapsed_ms=int((time.perf_counter() - t0) * 1000))
        self._ensure_meta_indexes()
        try:
            searcher = self._ensure_searcher()
            from hybrid_search import Filters      # noqa: PLC0415
            # 历史时间路由会把本轮的 allow_superseded 临时打开；不改实例属性，
            # 防止并发任务之间串味。
            historic = (self.allow_superseded if allow_superseded is None
                        else bool(allow_superseded))
            validity = "" if historic else "有效"
            national = self.NATIONAL_CATEGORIES
            cats = list(categories or self.categories)
            n = top or self.top
            traces: list[str] = []
            raw_hits: list[dict] = []
            used = None

            # 地域策略（全局，与主题无关）：
            #   没说地区 / 说全国 → 只放行国家级法规。LAW_RAG 的 regions=[] 是
            #   "不过滤"不是"只要全国"，所以必须用 category 白名单把 26550 部
            #   地方法规挡在池子外；auto_relax 也要关，否则命不够 5 条会放开地域。
            #   说了地区 → 两路检索合并：全国法保底 + 该地区法规，按分数取前 n。
            #   不能只查地区，否则像"保定被打伤"会丢掉治安管理处罚法这种全国法。
            is_national = region in ("", "全国")
            if is_national:
                f = Filters(validity=validity,
                            categories=cats or list(national), regions=[])
                plan, raw_hits, traces, used = searcher.search(
                    query, top=n, filters=f, allow_superseded=historic,
                    auto_relax=False)
            else:
                # 全国路必须剥掉地名：LAW_RAG 的 search() 里
                # `if plan.regions and not f.regions: f.regions = plan.regions`，
                # 传 regions=[] 会被 Rewriter 从 query 提取的地名反向覆盖，
                # 结果全国路也只剩地方法规。用中性词占位保住语义骨架。
                from retrieval.query_enhance import _REGION_WORDS
                nat_query = query
                for w in _REGION_WORDS:
                    if w in nat_query:
                        nat_query = nat_query.replace(w, "")
                nat_query = nat_query.strip() or query
                f_nat = Filters(validity=validity,
                                categories=cats or list(national), regions=[])
                _, nat_hits, tr_nat, _ = searcher.search(
                    nat_query, top=n, filters=f_nat,
                    allow_superseded=historic, auto_relax=False)
                f_loc = Filters(validity=validity, categories=[],
                                regions=[region])
                plan, loc_hits, tr_loc, used = searcher.search(
                    query, top=n, filters=f_loc,
                    allow_superseded=historic, auto_relax=False)
                traces = [f"[全国法] " + x for x in (tr_nat or [])] \
                    + [f"[{region}地方法规] " + x for x in (tr_loc or [])]
                # 给地方法规留配额：两路分数不完全可比，直接按分数合并时
                # 地方路常被全国法挤光，用户点名了地区却看不到当地规定。
                # 保底 1/3 席位，剩下的按分数排。
                local_quota = max(1, n // 3)
                merged = _merge_raw(nat_hits, loc_hits, 10_000)
                nat_keep = [h for h in merged if not _is_local(h)]
                loc_keep = [h for h in merged if _is_local(h)]
                raw_hits = (nat_keep[:n - min(local_quota, len(loc_keep))]
                            + loc_keep[:local_quota])
                raw_hits.sort(
                    key=lambda h: float(h.get("_score") or h.get("score") or 0.0),
                    reverse=True)
        except Exception as exc:                        # noqa: BLE001
            # 检索失败不能吃掉整轮对话：标降级，让模型在"无法条依据"下如实作答
            return RetrievalResult(
                query=query, degraded=True,
                reason=f"{type(exc).__name__}: {exc}",
                elapsed_ms=int((time.perf_counter() - t0) * 1000))

        normalized = [Hit.from_raw(h) for h in (raw_hits or [])]
        if historic:
            # 历史口径放行已废止，但"尚未生效"绝不能拿来回答过去的事实。
            normalized = [h for h in normalized if h.validity != "尚未生效"]
        return RetrievalResult(
            query=query,
            hits=normalized,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            filters=(used.describe() if used is not None else "")
                    + ("" if is_national else f" + 地域={region}")
                    + (" + 历史口径（含已废止）" if historic else ""),
            trace=list(traces or []),
        )


def _is_local(h: dict) -> bool:
    """LAW_RAG 原始 hit 是否地方法规：category 或 region 字段判定。"""
    return (str(h.get("category") or "") == "地方法规"
            or bool(str(h.get("region") or "")))


def _merge_raw(a: list[dict], b: list[dict], top: int) -> list[dict]:
    """合并两路检索结果：按 chunk_id 去重，按分数降序，取前 top 条。

    地区检索场景下全国法和地方法规可能都在池子里，同一条不能出现两次；
    分数是两路各自算的，量纲一致（都是 rerank 后的分值），可直接比较。
    """
    seen: set[str] = set()
    merged: list[dict] = []
    for h in list(a or []) + list(b or []):
        # 用 (法名, 条号) 去重：同一法条被切成多块时会重复出现，
        # 只按 chunk_id 去不掉。保留分数最高的那一块。
        title = str(h.get("title") or "")
        art = str(h.get("first_article") or h.get("article") or "")
        key = title + "｜" + art
        if key.strip("｜") and key in seen:
            continue
        if key.strip("｜"):
            seen.add(key)
        merged.append(h)
    merged.sort(key=lambda h: float(h.get("_score") or h.get("score") or 0.0), reverse=True)
    return merged[:top]


class NullEngine:
    """什么都不检的引擎：用于"明确不需要检索"的场景与离线测试。

    它和 LawRAGEngine 的区别是**不降级**（degraded=False），
    因为"我故意不检索"和"检索坏了"是两件事，上层要能区分。
    """

    def __init__(self, reason: str = "本次不检索"):
        self.reason = reason

    @property
    def available(self) -> bool:
        return False

    def check(self) -> tuple[bool, str]:
        return False, self.reason

    def search(self, query: str, *, top: int | None = None) -> RetrievalResult:
        return RetrievalResult(query=query, skipped=True, reason=self.reason)
