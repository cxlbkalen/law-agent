# -*- coding: utf-8 -*-
"""端到端验收：改写 → 预过滤 → 双路召回 → RRF → 重排，整条链路跑通并计时。"""
import sys
import time

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, rerank_search, THRESHOLD

QS = [
    "公司没签书面劳动合同，员工可以主张什么",
    "离婚时不满两周岁的小孩归谁",
    "合同违约了对方不赔怎么办",
    "小区电梯里的广告收入归业主吗",
    "被狗咬伤了找谁赔",
]

s = HybridSearcher()
rk = Reranker()
rk.score("预热", [])

print(f"FTS schema v2 = {s._fts_meta_ok()}\n")
for q in QS:
    t0 = time.perf_counter()
    plan = s.rewriter.rewrite(q)
    f = Filters()
    if plan.regions:
        f.regions = list(plan.regions)
    _, pool, trace, _ = s.search(q, top=40, filters=f)
    kept, info = rerank_search(s, rk, q, top=5, pool=40,
                               threshold=THRESHOLD, filters=f, cands=pool)
    dt = time.perf_counter() - t0
    n_cand = info.get("n_cand") if isinstance(info, dict) else info
    n_pass = info.get("n_pass") if isinstance(info, dict) else "?"
    print(f"【{q}】")
    print(f"   topics={plan.topics}  shape={plan.shape}  池 {len(pool)} 条  "
          f"过阈值 {n_pass}/{n_cand}  留 {len(kept)} 条  {dt:.2f}s")
    for i, item in enumerate(kept, 1):
        # kept 的元素形态依 rerank 版本而异：(row, score) / (score, row, seg)
        r = next((x for x in (item if isinstance(item, tuple) else [item])
                  if isinstance(x, dict)), None)
        sc = next((x for x in (item if isinstance(item, tuple) else [])
                   if isinstance(x, float)), None)
        if r is None:
            print("   ?", item)
            continue
        tail = f"  分 {sc:.3f}" if isinstance(sc, float) else ""
        print(f"   {i}. {r['title'][:34]:<36} 第{r.get('first_no')}-{r.get('last_no')}条"
              f"  {r['category']}{tail}")
    if not kept:
        print("   （无结果通过阈值）")
    print()
