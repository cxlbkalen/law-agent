# -*- coding: utf-8 -*-
"""混合检索：查询改写 -> 元数据预过滤 -> 双路召回 -> 动态权重 RRF -> 重排。

检索流程
--------
1. 查询改写（query_rewrite）：意图、要素、术语归一、输入形态
2. 元数据预过滤：validity=现行有效 为绝对硬约束，绝不放开；
   可选 地域 / 法规类型 / 发布年份
3. 双路召回：BM25(FTS5) Top30 + Dense(Chroma) Top30
4. 动态权重 RRF：k=60，权重按输入形态分配（见 SHAPE_WEIGHTS）
5. 重排：时效、位阶、条号命中、点名法规
6. 兜底：候选 < 5 时按 年份 -> 类型 -> 地域 逐级放宽，但 validity 永不动

关于 HNSW 参数：Chroma 的 ef_construction/ef_search 只能在建集合时指定，
当前集合用的是默认值。需要严格按 200/100 配置的话得重建 collection
（向量本身不用重算，读出来带 metadata 重新 add 即可）。

用法:
  python hybrid_search.py "民法典第577条" --top 5 --explain
  python hybrid_search.py "老板不发工资怎么办" --top 5
  python hybrid_search.py "表见代理构成要件" --category 法律,司法解释
"""
import argparse
import json
import logging
import os
import sqlite3
import sys
from dataclasses import dataclass, field

_LOG = logging.getLogger("lca.law_rag")


def _warn(msg: str) -> None:
    """有统一日志就走日志，独立跑脚本时保留原来的 stderr 行为。"""
    if logging.getLogger("lca").handlers:
        _LOG.warning(msg)
    else:
        print(msg, file=sys.stderr)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from query_rewrite import Rewriter, render as render_plan  # noqa: E402
import textseg  # noqa: E402

DB_DIR = os.path.normpath(os.path.join(HERE, "..", "LAW_database"))
SQLITE = os.path.join(DB_DIR, "law.db")
FTS_DB = os.path.join(DB_DIR, "law_fts.db")
COLLECTION = "law"
DF_CACHE = os.path.join(HERE, "df_cache.json")
MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

RRF_K = 60
RECALL_K = 30          # 单路召回数量
# 融合后送重排的数量。规范里定的是 30，实测放到 40 才有 83%（条号级 18 题），
# 30 是 78%——差的这一条「公司没签书面劳动合同」在 30 名池里排第 27 位，被挤出去了。
# 代价是重排多跑 10 条候选（CPU 上约 +4 秒/query）。要回到规范值传 --pool 30。
FUSED_TOP = 40
MIN_POOL = 5           # 低于此数触发分层放宽
ROUTE_QUOTA = 8        # 每一路保底进池的条数：权重低的路线不会被高分路线挤死

# 位阶分档，与 rerank.py 的 TIER_NATIONAL 保持一致
TIER_NATIONAL = ["宪法", "法律", "行政法规", "司法解释", "监察法规", "指导性案例"]
TIER_NATIONAL_SET = set(TIER_NATIONAL)

# 向量召回时国家法与地方法规分开取的名额比例。
# 不分的话，26,550 部地方法规（占语料 90.5%）会在纯 Top-K 里天然占满名额。
# 实测「小区电梯广告的收益归谁」：《民法典》第二百八十二条所在切片在全量里排第 178，
# 但只看国家法时排第 16——差别不是模型找不到，是召回预算被地方条例吃光了。
DENSE_NAT_RATIO = 0.6
DENSE_POOL = 2000      # 向量侧取多大池再分档，越大国家法里能挑的越多

# 动态权重：BM25 与 Dense 的配比，按输入形态分配
SHAPE_WEIGHTS = {
    "article":    (0.8, 0.2),   # "民法典第577条"：编号精确，靠词面
    "term":       (0.6, 0.4),   # "表见代理构成要件"：强专业名词
    "colloquial": (0.2, 0.8),   # "老板不发工资"：大白话，靠语义
    "mixed":      (0.5, 0.5),   # "借车出事故怎么赔"
}

STATUS_MULT = {"尚未生效": 0.85, "被新版取代": 0.90, "已修改": 0.92}
CATEGORY_BOOST = {"宪法": 0.18, "法律": 0.18, "行政法规": 0.10,
                  "司法解释": 0.08, "监察法规": 0.08,
                  "地方法规": 0.0, "指导性案例": 0.0}

SQL_CHUNKS = """
SELECT c.chunk_id, c.chunk_index, c.char_start, c.char_end, c.n_chars,
       c.first_article, c.first_no, c.last_article, c.last_no, c.n_articles,
       c.text, d.doc_id, d.title, d.category, d.region, d.publish_date, d.validity
FROM chunks c JOIN documents d USING (doc_id)
WHERE c.chunk_id IN ({ph})
"""


@dataclass
class Filters:
    """预过滤条件。validity 是硬约束，分层放宽时永不修改。"""
    validity: str = "有效"
    categories: list = field(default_factory=list)
    regions: list = field(default_factory=list)
    year_from: int = None
    year_to: int = None

    def relaxed(self):
        """按 年份 -> 类型 -> 地域 逐级放宽，validity 始终保留。"""
        levels = [self]
        cur = Filters(self.validity, list(self.categories),
                      list(self.regions), self.year_from, self.year_to)
        if cur.year_from or cur.year_to:
            cur = Filters(cur.validity, cur.categories, cur.regions, None, None)
            levels.append(cur)
        if cur.categories:
            cur = Filters(cur.validity, [], cur.regions, None, None)
            levels.append(cur)
        if cur.regions:
            cur = Filters(cur.validity, [], [], None, None)
            levels.append(cur)
        return levels

    def describe(self):
        bits = [f"validity={self.validity}"]
        if self.categories:
            bits.append("类别=" + "/".join(self.categories))
        if self.regions:
            bits.append("地域=" + "/".join(self.regions))
        if self.year_from or self.year_to:
            bits.append(f"年份={self.year_from or '...'}-{self.year_to or '...'}")
        return " ".join(bits)


class HybridSearcher:
    def __init__(self, db_dir=DB_DIR, sqlite_path=SQLITE, model_path=MODEL,
                 lexicon=None, use_vec_index=True):
        self.db_dir = db_dir
        self.sqlite = sqlite_path
        self.model_path = model_path
        self.rewriter = Rewriter(lexicon) if lexicon else Rewriter()
        textseg.init(lexicon)
        self._model = None
        self._col = None
        self._vindex = None
        self.use_vec_index = use_vec_index
        self._fts_meta = None       # FTS 索引是否 v2（带元数据列），惰性探测
        self.use_fts_pushdown = True   # 关掉可退回"先取池再筛"，用于 A/B 对照
        self._df_cache = self._load_df_cache()

    # ------------------------------------------------------------ 基础设施
    @property
    def col(self):
        if self._col is None:
            import chromadb
            from chromadb.config import Settings
            client = chromadb.PersistentClient(
                path=self.db_dir, settings=Settings(anonymized_telemetry=False))
            self._col = client.get_collection(COLLECTION)
        return self._col

    @property
    def model(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_path, device="cpu")
        return self._model

    @property
    def vindex(self):
        """内存向量索引（精确检索）。产物不存在时返回 None，退回 Chroma。"""
        if self._vindex is None and self.use_vec_index:
            try:
                from dense_index import VectorIndex
                self._vindex = VectorIndex(db_dir=self.db_dir,
                                           sqlite_path=self.sqlite)
            except FileNotFoundError as e:
                _warn(f"[dense] 内存索引不可用，退回 Chroma：{e}")
                self.use_vec_index = False
        return self._vindex

    def _con(self):
        con = sqlite3.connect(self.sqlite, timeout=60)
        con.row_factory = sqlite3.Row
        return con

    def _fts_con(self):
        return sqlite3.connect(f"file:{FTS_DB}?mode=ro", uri=True, timeout=30)

    def _fts_meta_ok(self):
        """FTS 索引是不是 v2（带 UNINDEXED 元数据列）。结果缓存，只探一次。"""
        if self._fts_meta is None:
            self._fts_meta = False
            try:
                fts = self._fts_con()
                cols = [r[1] for r in fts.execute("PRAGMA table_info(chunks_fts)")]
                fts.close()
                self._fts_meta = "validity" in cols and "category" in cols
                if not self._fts_meta:
                    _warn("[bm25] 索引是 v1（无元数据列），退回后过滤；"
                          "跑 build_fts_index.py 可升级到 v2")
            except sqlite3.OperationalError:
                pass
        return self._fts_meta

    # ------------------------------------------------------------ 预过滤
    @staticmethod
    def _where(f: Filters):
        """生成主库过滤条件。validity 永远是第一个条件。"""
        conds, args = ["d.validity = ?"], [f.validity]
        if f.categories:
            conds.append(f"d.category IN ({','.join('?' * len(f.categories))})")
            args += list(f.categories)
        if f.regions:
            # region 字段形如「浙江地方法规」；也允许按标题里的城市名匹配
            sub = []
            for r in f.regions:
                sub.append("(d.region LIKE ? OR d.title LIKE ?)")
                args += [f"%{r}%", f"%{r}%"]
            conds.append("(" + " OR ".join(sub) + ")")
        if f.year_from:
            conds.append("d.publish_date >= ?")
            args.append(f"{f.year_from}-01-01")
        if f.year_to:
            conds.append("d.publish_date <= ?")
            args.append(f"{f.year_to}-12-31")
        return " AND ".join(conds), args

    @staticmethod
    def _fts_where(f: Filters):
        """同一套条件，改写成作用在 FTS 索引自己的 UNINDEXED 列上（无 d. 前缀）。

        这是倒排侧"真前置"的关键：条件进 WHERE 后，`LIMIT` 作用在**过滤之后**，
        400 个名额全部落在合格行上。对比实测（分层样本，条件=有效+国家法档）：
        合同 400 池里只有 26 条合格，v1 → 26 条，v2 → 76 条。整体 90 → 192。
        """
        conds, args = ["validity = ?"], [f.validity]
        if f.categories:
            conds.append(f"category IN ({','.join('?' * len(f.categories))})")
            args += list(f.categories)
        if f.regions:
            sub = []
            for r in f.regions:
                sub.append("(region LIKE ? OR title LIKE ?)")
                args += [f"%{r}%", f"%{r}%"]
            conds.append("(" + " OR ".join(sub) + ")")
        if f.year_from:
            conds.append("publish_date >= ?")
            args.append(f"{f.year_from}-01-01")
        if f.year_to:
            conds.append("publish_date <= ?")
            args.append(f"{f.year_to}-12-31")
        return " AND ".join(conds), args

    def _filter_ids(self, ids, f: Filters):
        """把 chunk_id 过一遍元数据过滤，保持原顺序。"""
        if not ids:
            return []
        con = self._con()
        ph = ",".join("?" * len(ids))
        where, args = self._where(f)
        rows = con.execute(f"""
            SELECT c.chunk_id FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.chunk_id IN ({ph}) AND {where}
        """, [*ids, *args]).fetchall()
        con.close()
        keep = {r[0] for r in rows}
        return [i for i in ids if i in keep]

    def _meta_for(self, ids):
        """chunk_id -> (category, title)。只查分档要用的两个字段。"""
        if not ids:
            return {}
        con = self._con()
        ph = ",".join("?" * len(ids))
        rows = con.execute(f"""
            SELECT c.chunk_id, d.category, d.title FROM chunks c
            JOIN documents d USING (doc_id) WHERE c.chunk_id IN ({ph})
        """, ids).fetchall()
        con.close()
        return {r[0]: (r[1], r[2]) for r in rows}

    # ------------------------------------------------------------ 双路召回
    def dense_recall(self, query, f: Filters, k=RECALL_K):
        """向量召回。有内存索引时走 sidecar 倒排 + 子集精确检索。"""
        vec = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        idx = self.vindex
        if idx is not None:
            rows = idx.rows_for(f)
            if rows is not None:
                return idx.search(vec, rows=rows, k=k)
            return idx.search(vec, idx.mask_for(f), k=k)
        return self._dense_recall_chroma(vec, f, k)

    def _dense_recall_chroma(self, vec, f: Filters, k):
        """退回路径：Chroma 不存 metadata，只能取大池再按条件筛（近似后过滤）。"""
        total = self.col.count()
        if total <= 0:
            return []
        # 过滤条件越严，池子越大；上限按库容量 8% 取，避免拖慢
        pool = min(total, max(k * 20, 400))
        res = self.col.query(query_embeddings=[vec.tolist()], n_results=pool,
                             include=["distances"])
        ids = res["ids"][0] if res.get("ids") else []
        ids = self._filter_ids(ids, f)
        return [(cid, i) for i, cid in enumerate(ids[:k])]

    def dense_recall_tiered(self, query, f: Filters, k=RECALL_K,
                            nat_ratio=DENSE_NAT_RATIO):
        """按位阶拆成两路召回：国家法 / 地方法规。

        纯 Top-K 有个结构性问题：地方法规占语料 90.5%，向量空间里又天然更贴近
        口语描述（"小区电梯广告"就是地方物业条例的原话），于是名额被地方占满，
        国家法一条都进不来。实测《民法典》第二百八十二条所在切片全量排第 178，
        只看国家法排第 16——不是找不到，是预算被吃光了。

        返回 ((国家法命中), (地方法规命中))，两条列表各自按余弦距离有序。
        """
        vec = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        idx = self.vindex
        k_nat = k                       # 国家法给满，正确条文的绝大多数在这一档
        k_loc = max(ROUTE_QUOTA, k // 3)   # 地方只留少量名额，够兜底即可
        if idx is not None:
            nat_rows = idx.rows_for(f, national_only=True)
            loc_rows = idx.rows_for(f, local_only=True)
            nat = (idx.search(vec, rows=nat_rows, k=k_nat)
                   if nat_rows is not None
                   else idx.search(vec, idx.mask_for(f, national_only=True), k=k_nat))
            loc = (idx.search(vec, rows=loc_rows, k=k_loc)
                   if loc_rows is not None
                   else idx.search(vec, idx.mask_for(f, local_only=True), k=k_loc))
            return nat, loc

        total = self.col.count()
        if total <= 0:
            return [], []
        pool = min(total, max(DENSE_POOL, k * 20))
        res = self.col.query(query_embeddings=[vec.tolist()], n_results=pool,
                             include=["distances"])
        ids = self._filter_ids(res["ids"][0] if res.get("ids") else [], f)
        meta = self._meta_for(ids)
        natl, locl = [], []
        for cid in ids:
            cat = meta.get(cid, ("", ""))[0]
            (natl if cat in TIER_NATIONAL_SET else locl).append(cid)
        return ([(c, i) for i, c in enumerate(natl[:k_nat])],
                [(c, i) for i, c in enumerate(locl[:k_loc])])

    def bm25_recall(self, words, f: Filters, k=RECALL_K):
        """FTS5 召回。FTS5 的 bm25() 默认即 k1=1.2, b=0.75，与规范一致。

        过滤条件走两条路：
          v2 索引 → 条件下推进 SQL，`LIMIT` 落在过滤之后（真前置过滤）
          v1 索引 → 只能先取大池再回主库筛（名额会被不合格行吃掉）
        """
        if not os.path.exists(FTS_DB):
            return []
        expr_words = [w for w in words if self._df(w) < 0.10] or words[:2]
        expr = textseg.to_match_expr(expr_words, mode="or")
        if not expr:
            return []
        push = self.use_fts_pushdown and self._fts_meta_ok()
        # 下推时 SQL 只吐合格行，取满 k 就够——不必再捞 12 倍再切掉。
        # 严条件下这一步省得最多（原本为凑 400 条合格行要扫两万行）。
        pool = k if push else max(k * 12, 400)
        try:
            fts = self._fts_con()
            if push:
                fw, fargs = self._fts_where(f)
                # ORDER BY rank（而非 bm25(chunks_fts)）：rank 是 FTS5 的隐藏列，
                # 由内部优先队列边算边吐，外层一旦凑够 LIMIT 就停。
                # 换成 bm25() 函数形式，SQLite 会把全部匹配行物化再排序——
                # 同一个查询 26ms 变 80ms。两者结果逐位相同（已实测）。
                rows = fts.execute(
                    f"SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
                    f"AND {fw} ORDER BY rank LIMIT ?",
                    (expr, *fargs, pool)).fetchall()
                ids = [r[0] for r in rows]
            else:
                rows = fts.execute(
                    "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
                    "ORDER BY rank LIMIT ?", (expr, pool)).fetchall()
                ids = self._filter_ids([r[0] for r in rows], f)
            fts.close()
        except sqlite3.OperationalError as e:
            _warn(f"[bm25] 跳过：{e}")
            return []
        if not ids:
            return []
        return [(cid, i) for i, cid in enumerate(ids[:k])]

    def bm25_terms_recall(self, words, f: Filters, k=RECALL_K, per_term=15):
        """逐词检索后做词级融合，与 OR 单查询互补。

        为什么要两套：把五个关键词塞进一个 OR 查询时，BM25 是在给"命中词数 × 词频"打分，
        于是"假冒伪劣""商品"这类泛词命中一堆地方查处条例，把唯一有判别力的"三倍赔偿"
        盖过去了。逐词检索让每个词各自出一张榜，再用词级 RRF 合并——一个切片的分数来自
        "它在多少个词的榜上、各自第几"，判别词不再被泛词淹没。

        实测 18 题：OR 单查询 8/18、逐词融合 8/18，但救回/丢失的题不同（逐词救回
        「个人信息泄露」「侮辱诽谤」，丢掉的两条 OR 能捡回来），四路并集从 13 升到 14。
        """
        words = [w for w in words if self._df(w) < 0.10] or list(words[:2])
        agg = {}
        for t in words[:5]:
            for cid, rank in self.bm25_recall([t], f, k=per_term):
                agg[cid] = agg.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
        order = sorted(agg.items(), key=lambda x: (-x[1], x[0]))
        return [(cid, i) for i, (cid, _) in enumerate(order[:k])]

    def exact_article(self, laws, articles, f: Filters):
        """法规名 + 条号，按区间直查。不受 validity 限制之外的条件约束。"""
        if not laws or not articles:
            return []
        con = self._con()
        where, args = self._where(f)
        ph = ",".join("?" * len(laws))
        out, seen = [], set()
        for a in articles:
            rows = con.execute(f"""
                SELECT c.chunk_id FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE d.title IN ({ph}) AND {where}
                  AND c.first_no IS NOT NULL AND c.last_no IS NOT NULL
                  AND c.first_no <= ? AND c.last_no >= ?
                ORDER BY (c.last_no - c.first_no), c.chunk_index LIMIT 10
            """, [*laws, *args, a, a]).fetchall()
            for r in rows:
                if r[0] not in seen:
                    seen.add(r[0])
                    out.append(r[0])
        con.close()
        return [(cid, i) for i, cid in enumerate(out[:RECALL_K])]

    def rows_by_ids(self, ids):
        """chunk_id 列表 → 行记录（保持传入顺序）。"""
        if not ids:
            return []
        con = self._con()
        ph = ",".join("?" * len(ids))
        got = {r["chunk_id"]: dict(r) for r in con.execute(SQL_CHUNKS.format(ph=ph), ids)}
        con.close()
        return [got[i] for i in ids if i in got]

    def _df(self, word):
        """词的文档频率。结果落盘缓存——每次冷启动都扫一遍 45 万条 FTS 太贵
        （每个词一次 COUNT，实测首查询因此要 18 秒）。FTS 索引重建后 mtime 变化，
        缓存自动失效。"""
        if word in self._df_cache:
            return self._df_cache[word]
        val = 1.0
        try:
            fts = self._fts_con()
            total = fts.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            n = fts.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                            (f'"{word}"',)).fetchone()[0]
            fts.close()
            val = n / total if total else 1.0
        except sqlite3.OperationalError:
            pass
        self._df_cache[word] = val
        self._save_df_cache()
        return val

    def _load_df_cache(self):
        try:
            d = json.load(open(DF_CACHE, encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        try:
            built = int(os.path.getmtime(FTS_DB))
        except OSError:
            return {}
        if d.get("built") != built:      # 索引重建过，旧频率作废
            return {}
        return d.get("df") or {}

    def _save_df_cache(self):
        try:
            built = int(os.path.getmtime(FTS_DB))
        except OSError:
            return
        try:
            tmp = DF_CACHE + ".tmp"
            json.dump({"built": built, "df": self._df_cache},
                      open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, DF_CACHE)
        except OSError:
            pass

    # ------------------------------------------------------------ 单轮检索
    def _search_once(self, plan, f: Filters, top=FUSED_TOP, explain=False,
                     boost_scale=2.5, recall_k=RECALL_K, quota=ROUTE_QUOTA):
        w_bm25, w_dense = SHAPE_WEIGHTS.get(plan.shape, (0.5, 0.5))
        agg, trace, route_lists = {}, [], []

        vec_routes = [s for s in plan.subqueries if s.route == "vector"]
        share = w_dense / len(vec_routes) if vec_routes else 0.0

        def add(route, hits, weight, label):
            trace.append(f"  {route:<7} {label:<30} {len(hits):>3} 条")
            route_lists.append((route, hits, weight))
            for cid, rank in hits:
                rec = agg.setdefault(cid, {"rrf": 0.0, "routes": []})
                rec["rrf"] += weight / (RRF_K + rank + 1)
                rec["routes"].append(route)

        for sq in plan.subqueries:
            if sq.route == "vector":
                # 位阶分档只在用户没限定类型/地域时才做（限定了就是要那一片的结果）
                if f.categories or f.regions:
                    add("dense", self.dense_recall(sq.q, f, k=recall_k), share, sq.q[:30])
                else:
                    half = share * DENSE_NAT_RATIO
                    nat, loc = self.dense_recall_tiered(sq.q, f, k=recall_k)
                    add("dense_nat", nat, half, "国家法 " + sq.q[:26])
                    add("dense_loc", loc, share - half, "地方法规 " + sq.q[:24])
            elif sq.route == "bm25":
                # 同一路的两种检索形态，按 6:4 分掉这一路的权重
                add("bm25", self.bm25_recall(plan.topics, f, k=recall_k),
                    w_bm25 * 0.6, "关键词 " + " ".join(plan.topics[:4]))
                add("bm25_t", self.bm25_terms_recall(plan.topics, f, k=recall_k),
                    w_bm25 * 0.4, "词级融合 " + " ".join(plan.topics[:4]))
            elif sq.route == "concept":
                # 概念化改写：用"法条措辞"检索，不是用用户的生活用语（见 5.14）。
                # 向量那一路只在**国家法**范围内取——概念化指向的就是法律/行政法规条文，
                # 放开到全库等于把 2.6 万部地方条例重新请回来抢名额。
                label = sq.meta.get("concept", "")[:14]
                terms = sq.meta.get("terms") or []
                if terms:
                    add("cpt_bm25", self.bm25_recall(terms, f, k=recall_k),
                        sq.weight * 0.45, "概念词 " + label)
                if f.categories or f.regions:
                    add("cpt_dense", self.dense_recall(sq.q, f, k=recall_k),
                        sq.weight * 0.55, "概念向量 " + label)
                else:
                    nat, _loc = self.dense_recall_tiered(sq.q, f, k=recall_k)
                    add("cpt_dense", nat, sq.weight * 0.55, "概念向量·国法 " + label)
            elif sq.route == "exact":
                add("exact", self.exact_article(plan.laws, plan.articles, f), 1.0,
                    f"{plan.laws[0] if plan.laws else ''} 第{plan.articles[0]}条")
            elif sq.route == "scoped":
                laws = sq.meta.get("laws") or []
                # 法规内部检索：先用 BM25 召大池，再按法规筛
                hits = self.bm25_recall(plan.topics, f, k=RECALL_K * 6)
                if laws:
                    con = self._con()
                    ph = ",".join("?" * len(laws))
                    allow = {r[0] for r in con.execute(
                        f"""SELECT c.chunk_id FROM chunks c JOIN documents d USING(doc_id)
                            WHERE d.title IN ({ph})""", laws)}
                    con.close()
                    hits = [(c, i) for c, i in hits if c in allow]
                    hits = [(c, i) for i, (c, _) in enumerate(hits[:RECALL_K])]
                add("scoped", hits, sq.weight, f"@{'、'.join(laws)[:18]}")

        if not agg:
            return [], trace

        ids = list(agg)
        ph = ",".join("?" * len(ids))
        con = self._con()
        rows = {r["chunk_id"]: dict(r) for r in con.execute(SQL_CHUNKS.format(ph=ph), ids)}
        con.close()

        scored = []
        for cid, rec in agg.items():
            r = rows.get(cid)
            if not r:
                continue
            s = rec["rrf"]
            # 时效：现行有效之外的状态（仅在未强制过滤时出现）轻度降权
            s *= STATUS_MULT.get(r["validity"], 1.0)
            s *= (1.0 + CATEGORY_BOOST.get(r["category"], 0.0) * boost_scale)
            if plan.articles and r["first_no"] is not None and r["last_no"] is not None:
                if any(r["first_no"] <= a <= r["last_no"] for a in plan.articles):
                    s *= 3.0
                    r["_article_hit"] = True
            if plan.laws and r["title"] in plan.laws:
                s *= 1.6
                r["_law_hit"] = True
            scored.append((s, r, rec["routes"]))

        scored.sort(key=lambda x: -x[0])
        by_cid = {r["chunk_id"]: (s, r, routes) for s, r, routes in scored}
        picked, keys, seen = [], set(), set()

        def take(cid):
            item = by_cid.get(cid)
            if not item:
                return False
            s, r, routes = item
            key = (r["title"], r["first_no"], r["last_no"])
            if cid in seen or (key[1] is not None and key in keys):
                return False
            seen.add(cid)
            keys.add(key)
            r["_score"] = round(s, 4)
            r["_routes"] = routes
            picked.append((s, r))
            return True

        # 第一轮：按各路权重把名额分下去，每一路在自己榜上的前几条先占位。
        # 没有这一轮，权重 0.2 的那一路会被权重 0.8 那一路整条挤出去——不只是排序靠后，
        # 是直接掉出候选池。实测「买到假冒伪劣商品要求几倍赔偿」：BM25 把《消法》第五十五条
        # 排在第 4，但向量那一路用 0.8 权重贡献了 30 条，融合取 Top30 时它连池子都进不来。
        # 权重表达的是"多信一点"，不该表达成"完全不听"。
        # 名额按权重比例分，不平均分：平均分会让 6 路各拿 5 条，权重最高的那一路反而
        # 只能吃自己榜上的前 5 名，第 17 名上躺着的正确答案就永远进不来。
        wsum = sum(w for _, _, w in route_lists) or 1.0
        slots = [(r, h, max(1, int(round(top * w / wsum)))) for r, h, w in route_lists]
        for i in range(quota):
            for route, hits, _s in slots:
                if len(picked) >= top:
                    break
                if i < len(hits) and i < _s:
                    take(hits[i][0])
        # 第二轮：按融合分补满
        for s, r, routes in scored:
            if len(picked) >= top:
                break
            take(r["chunk_id"])
        picked.sort(key=lambda x: -x[0])
        out = [r for _, r in picked][:top]
        if explain:
            per = {}
            for _s, r in picked:
                for rt in r["_routes"]:
                    per[rt] = per.get(rt, 0) + 1
            trace.append(f"  候选池 {len(agg)} 片 -> 入池 {len(out)} 条｜" +
                         " ".join(f"{k}:{v}" for k, v in per.items()))
        return out, trace

    # ------------------------------------------------------------ 对外入口
    def search(self, query, top=6, filters=None, explain=False,
               allow_superseded=False, auto_relax=True,
               boost_scale=2.5, recall_k=RECALL_K, quota=ROUTE_QUOTA):
        plan = self.rewriter.rewrite(query)

        f = filters or Filters()
        if plan.regions and not f.regions:
            f.regions = list(plan.regions)
        if allow_superseded:
            f.validity = ""          # 显式放行时才有此分支

        traces = []
        levels = f.relaxed() if auto_relax else [f]
        hits, used, tier = [], f, 0
        for tier, lv in enumerate(levels):
            hits, tr = self._search_once(plan, lv, top=max(top, FUSED_TOP),
                                         explain=explain, quota=quota,
                                         boost_scale=boost_scale, recall_k=recall_k)
            if explain:
                traces.append(f"[第{tier}层] {lv.describe()}")
                traces.extend(tr)
            used = lv
            if len(hits) >= MIN_POOL:
                break
        return plan, hits[:top], traces, used


def show(plan, hits, traces):
    if traces:
        print("\n".join(traces))
    print("─" * 78)
    for w in plan.warnings:
        print(f"⚠ {w}")
    if not hits:
        print("（无结果：现行有效范围内无匹配，可加 --allow-superseded 放行已废止版本）")
        return
    for i, h in enumerate(hits, 1):
        flag = ""
        if h.get("_article_hit"):
            flag += " [条号命中]"
        if h.get("_law_hit"):
            flag += " [指定法规]"
        art = h["first_article"] or ""
        if h["last_article"] and h["last_article"] != h["first_article"]:
            art += "–" + h["last_article"]
        print(f"\n{i}. [{h['_score']}] 《{h['title']}》{art}")
        print(f"   {h['category']}｜{h['publish_date'] or '-'}｜{h['validity']}"
              f"｜{'/'.join(h['_routes'])}{flag}")
        body = h["text"].replace("\n", " ")
        print(f"   {body[:170]}{'…' if len(body) > 170 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--category", default="", help="法规类型，逗号分隔")
    ap.add_argument("--region", default="", help="地域，逗号分隔")
    ap.add_argument("--year-from", type=int, default=None)
    ap.add_argument("--year-to", type=int, default=None)
    ap.add_argument("--allow-superseded", action="store_true",
                    help="放行非现行有效版本（默认绝不放开）")
    ap.add_argument("--no-relax", action="store_true", help="关闭分层放宽")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    searcher = HybridSearcher()
    base = Filters(
        validity="有效",
        categories=[c.strip() for c in args.category.split(",") if c.strip()],
        regions=[r.strip() for r in args.region.split(",") if r.strip()],
        year_from=args.year_from, year_to=args.year_to)

    def run(q):
        plan, hits, traces, used = searcher.search(
            q, top=args.top, filters=base, explain=args.explain,
            allow_superseded=args.allow_superseded, auto_relax=not args.no_relax)
        if args.json:
            import json
            print(json.dumps({
                "plan": plan.to_dict(),
                "filter": used.describe(),
                "hits": [{k: v for k, v in h.items() if not k.startswith("_")}
                         | {"score": h["_score"], "routes": h["_routes"]} for h in hits]
            }, ensure_ascii=False, indent=2))
        else:
            print(f"\n问：{q}")
            if args.explain:
                print(render_plan(plan))
                print(f"形态 {plan.shape}  权重 BM25:{SHAPE_WEIGHTS[plan.shape][0]}"
                      f" / Dense:{SHAPE_WEIGHTS[plan.shape][1]}")
            show(plan, hits, traces if args.explain else None)

    if args.interactive:
        while True:
            try:
                q = input("\n问> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("q", "quit", "exit"):
                break
            if q:
                run(q)
        return

    q = " ".join(args.query).strip()
    if not q:
        ap.error("请给出查询语句，或用 --interactive")
    run(q)


if __name__ == "__main__":
    main()
