# -*- coding: utf-8 -*-
"""内存向量索引：精确的前置过滤检索。

为什么不用 HNSW 做过滤检索
--------------------------
「先按元数据过滤，再在剩下的集合里算相似度」在余弦下是**精确**的：
    TopK(q, 子集) ≡ TopK(q, 全库) ∩ 子集
因为打分只跟 query 和单个向量有关，跟候选集合无关。但 ANN 做不到这个等式——
它得先在图上走完再筛，筛完不够就放宽，于是出现"正确答案排第 178"这种结果。

所以正确的做法是：元数据（关系库）先定集合 → 只在集合内算相似度。
本模块把向量放进一个连续的 .npy 里，用 BLAS 直接算，45 万 × 512 全库只要 30ms，
比从 Chroma 按 id 分批取向量（30 万条要 9.5 秒）快两个数量级。

实测（本机，452,835 × 512）：
  - 全库矩阵乘 27.5ms + 取 Top50 2.8ms
  - 加掩码（np.where）额外 ~1ms
  - Chroma HNSW 取 2000 池一次 1523ms，且是近似

用法:
  from dense_index import VectorIndex
  idx = VectorIndex()
  mask = idx.mask_for(filters)        # Filters 对象，鸭子类型
  hits = idx.search(qvec, mask, k=30) # [(chunk_id, rank)]
"""
import json
import os
import sqlite3
import time

import numpy as np

from meta_index import MetaIndex

HERE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.normpath(os.path.join(HERE, "..", "LAW_database"))
SQLITE = os.path.join(DB_DIR, "law.db")
NPY = os.path.join(DB_DIR, "vecs.fp32.npy")
IDS = os.path.join(DB_DIR, "vecs.ids.json")

TIER_NATIONAL = ("宪法", "法律", "行政法规", "司法解释", "监察法规", "指导性案例")


class VectorIndex:
    def __init__(self, db_dir=DB_DIR, sqlite_path=SQLITE, warm=True, verbose=True):
        self.db_dir = db_dir
        self.sqlite = sqlite_path
        self.npy = os.path.join(db_dir, "vecs.fp32.npy")
        self.ids_file = os.path.join(db_dir, "vecs.ids.json")
        self.verbose = verbose
        self._M = None
        self._ids = None
        self._pos = None
        self._valid = None
        self._cat = None
        self._cat_codes = {}
        self._mask_cache = {}
        self._meta_index = None
        if not os.path.exists(self.npy):
            raise FileNotFoundError(
                f"缺少 {self.npy}，先跑 python export_vectors.py")
        if warm:
            self._warm()

    # ---------------------------------------------------------------- 加载
    def _log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    def _warm(self):
        t = time.time()
        M = self.M
        M.sum(axis=1, dtype=np.float32)   # 摸一遍页，让 mmap 进页缓存
        self._log(f"[index] 预热 {M.shape[0]:,} × {M.shape[1]} 用时 {time.time()-t:.1f}s")

    @property
    def M(self):
        if self._M is None:
            self._M = np.load(self.npy, mmap_mode="r")
        return self._M

    @property
    def ids(self):
        if self._ids is None:
            self._ids = json.load(open(self.ids_file, encoding="utf-8"))
        return self._ids

    @property
    def pos(self):
        """chunk_id → 行号。Chroma 的 get 不保证返回顺序，一切按 id 查位置。"""
        if self._pos is None:
            self._pos = {cid: i for i, cid in enumerate(self.ids)}
        return self._pos

    @property
    def meta(self):
        """validity 布尔数组 + category 编码数组，各 0.45MB。"""
        if self._valid is None:
            t = time.time()
            n = len(self.ids)
            self._valid = np.zeros(n, dtype=bool)
            self._cat = np.full(n, -1, dtype=np.int8)
            con = sqlite3.connect(f"file:{self.sqlite}?mode=ro", uri=True)
            for cid, validity, cat in con.execute("""
                    SELECT c.chunk_id, d.validity, d.category
                    FROM chunks c JOIN documents d USING (doc_id)"""):
                i = self.pos.get(cid)
                if i is None:
                    continue
                if validity == "有效":
                    self._valid[i] = True
                code = self._cat_codes.get(cat)
                if code is None:
                    code = len(self._cat_codes)
                    self._cat_codes[cat] = code
                self._cat[i] = code
            con.close()
            self._log(f"[index] 元数据掩码就绪 {len(self._cat_codes)} 类，"
                      f"有效 {int(self._valid.sum()):,}，用时 {time.time()-t:.1f}s")
        return self._valid, self._cat

    # ---------------------------------------------------------------- 倒排索引
    @property
    def meta_index(self):
        if self._meta_index is None:
            self._meta_index = MetaIndex(self.db_dir, self.sqlite,
                                         self.ids_file, verbose=self.verbose)
        return self._meta_index

    def rows_for(self, f=None, *, national_only=False, local_only=False,
                 validity="有效"):
        """Filters → 向量行号数组。倒排不可用时返回 None，退回布尔掩码。"""
        return self.meta_index.rows_for(f, national_only=national_only,
                                        local_only=local_only, validity=validity)

    def warm_meta(self) -> bool:
        """启动预热：加载或构建 sidecar 倒排索引。"""
        return self.meta_index.ensure()

    # ---------------------------------------------------------------- 掩码
    def mask_for(self, f=None, national_only=False, local_only=False,
                 validity="有效"):
        """把过滤条件编译成一条布尔掩码。"""
        # Filters.validity 是唯一真源：allow_superseded 会把它置空，
        # 不能让这里的默认参数把放宽后的条件又悄悄收紧。
        if f is not None:
            validity = getattr(f, "validity", validity)
        key = (validity, tuple(getattr(f, "categories", ()) or ()),
               tuple(getattr(f, "regions", ()) or ()),
               getattr(f, "year_from", None), getattr(f, "year_to", None),
               national_only, local_only)
        if key in self._mask_cache:
            return self._mask_cache[key]

        valid, cat = self.meta
        n = len(valid)
        if validity == "有效":
            mask = valid.copy()
        elif validity:
            mask = self._mask_by_sql("d.validity = ?", [validity])
        else:
            mask = np.ones(n, dtype=bool)

        cats = tuple(getattr(f, "categories", ()) or ())
        if cats:
            codes = [self._cat_codes[c] for c in cats if c in self._cat_codes]
            if not codes:
                return np.zeros(n, dtype=bool)
            mask &= np.isin(cat, codes)

        if national_only:
            codes = [self._cat_codes[c] for c in TIER_NATIONAL if c in self._cat_codes]
            mask &= np.isin(cat, codes)
        elif local_only:
            codes = [self._cat_codes[c] for c in TIER_NATIONAL if c in self._cat_codes]
            mask &= ~np.isin(cat, codes)

        regions = tuple(getattr(f, "regions", ()) or ())
        if regions:
            conds, args = [], []
            for r in regions:
                conds.append("(d.region LIKE ? OR d.title LIKE ?)")
                args += [f"%{r}%", f"%{r}%"]
            mask &= self._mask_by_sql("(" + " OR ".join(conds) + ")", args)

        yf, yt = getattr(f, "year_from", None), getattr(f, "year_to", None)
        if yf or yt:
            conds, args = [], []
            if yf:
                conds.append("d.publish_date >= ?"), args.append(f"{yf}-01-01")
            if yt:
                conds.append("d.publish_date <= ?"), args.append(f"{yt}-12-31")
            mask &= self._mask_by_sql(" AND ".join(conds), args)

        self._mask_cache[key] = mask
        return mask

    def _mask_by_sql(self, where, args):
        n = len(self.ids)
        mask = np.zeros(n, dtype=bool)
        con = sqlite3.connect(f"file:{self.sqlite}?mode=ro", uri=True)
        pos = self.pos
        for (cid,) in con.execute(f"""
                SELECT c.chunk_id FROM chunks c JOIN documents d USING (doc_id)
                WHERE {where}""", args):
            i = pos.get(cid)
            if i is not None:
                mask[i] = True
        con.close()
        return mask

    # ---------------------------------------------------------------- 检索
    GATHER_MAX_ROWS = 120_000   # 超过这个数做全库矩阵乘更快，避免 giant fancy index

    def search(self, qvec, mask=None, k=30, rows=None):
        """精确 TopK。返回 [(chunk_id, rank)]，rank 从 0 起。

        rows 是倒排索引给出的候选行号；给了 rows 就不用再传 mask。
        """
        return [(cid, r) for r, (cid, _s) in
                enumerate(self.search_with_scores(qvec, mask, k, rows))]

    def search_with_scores(self, qvec, mask=None, k=30, rows=None):
        q = np.asarray(qvec, dtype=np.float32).reshape(-1)

        # 倒排命中少量行时，只把这些向量 gather 出来算点积：
        # 全国法约 2 万行，比 45 万行全库乘少一个数量级。
        if rows is not None and len(rows) <= self.GATHER_MAX_ROWS:
            rows = np.asarray(rows, dtype=np.int64)
            if rows.size == 0:
                return []
            sims = self.M[rows] @ q                  # 行序与 ids.json 严格一致
            k = min(k, sims.shape[0])
            idx = np.argpartition(-sims, k - 1)[:k]
            idx = idx[np.argsort(-sims[idx])]
            return [(self.ids[int(rows[i])], float(sims[i])) for i in idx]

        # 大候选集 / 旧调用方：全库矩阵乘 + 掩码，逻辑保持不变。
        if rows is not None and len(rows) > self.GATHER_MAX_ROWS:
            mask = np.zeros(self.M.shape[0], dtype=bool)
            mask[np.asarray(rows, dtype=np.int64)] = True
        if mask is not None:
            n_ok = int(mask.sum())
            if n_ok == 0:
                return []
            k = min(k, n_ok)
        sims = self.M @ q
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        k = min(k, sims.shape[0])
        if k <= 0:
            return []
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self.ids[i], float(sims[i])) for i in idx]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="共有部分 收益归属 业主 建筑物区分所有权")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-warm", action="store_true")
    args = ap.parse_args()

    from hybrid_search import HybridSearcher, QUERY_PREFIX, Filters
    s = HybridSearcher()
    idx = VectorIndex(warm=not args.no_warm)
    qv = s.model.encode([QUERY_PREFIX + args.text], normalize_embeddings=True)[0]

    for label, kw in [("全库", dict(validity="")),
                      ("有效", dict(validity="有效")),
                      ("有效∩国家法", dict(validity="有效", national_only=True)),
                      ("有效∩国家法∩2020后", dict(validity="有效", national_only=True,
                                                  f=type("F", (), {"year_from": 2020})()))]:
        t = time.time()
        mask = idx.mask_for(**kw)
        t_mask = time.time() - t
        t = time.time()
        hits = idx.search_with_scores(qv, mask, k=args.k)
        t_q = time.time() - t
        print(f"\n{label}（{int(mask.sum()):,} 条）掩码 {t_mask*1000:.0f}ms + 检索 {t_q*1000:.0f}ms")
        for cid, sc in hits:
            print(f"   {sc:.4f} {cid}")
