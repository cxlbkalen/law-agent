# -*- coding: utf-8 -*-
"""能不能少排一点：融合池 40 → 24 送重排，Top5 损失多少。

跳过重排整体不成立（RRF Top5 只有 11/18），但"少送几条"可能是划算的——
重排耗时近似线性于候选数，砍到 24 条约省 40%。

注意这里不是调 --pool（那会同时减少召回深度，混淆变量），
而是固定 RRF 召回 40 条，只把前 N 条送进 cross-encoder。
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher, Filters   # noqa: E402
from rerank import Reranker, rerank_search          # noqa: E402
from eval_chain import hit                          # noqa: E402

NS = [40, 24]


def main():
    qs = [json.loads(l) for l in open(os.path.join(HERE, "eval_set.jsonl"),
                                      encoding="utf-8") if l.strip()]
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    res = {n: {"hit": 0, "t1": 0, "sec": 0.0, "miss": []} for n in NS}
    for item in qs:
        q, truth = item["q"], item["truth"]
        plan = s.rewriter.rewrite(q)
        f = Filters()
        if plan.regions:
            f.regions = list(plan.regions)
        _, cands, _, _ = s.search(q, top=40, filters=f)
        for n in NS:
            sub = cands[:n]
            t = time.perf_counter()
            kept, _ = rerank_search(s, rk, q, top=5, pool=n, filters=f, cands=sub)
            res[n]["sec"] += time.perf_counter() - t
            got = any(hit(r, truth) for _v, r, _b in kept)
            if got:
                res[n]["hit"] += 1
            else:
                res[n]["miss"].append(q)
            if kept and hit(kept[0][1], truth):
                res[n]["t1"] += 1
        print(f"  {q[:26]}", flush=True)

    n_tot = len(qs)
    print("\n" + "=" * 84)
    print(f"融合池大小对比｜{n_tot} 题｜只改送进重排的条数，不改召回")
    print("=" * 84)
    print(f"  {'候选数':>6}{'Top1':>8}{'Top5':>8}{'平均耗时':>10}{'相对':>8}")
    base = res[40]["sec"]
    for n in NS:
        r = res[n]
        print(f"  {n:>6}{r['t1']:>8}{r['hit']:>8}"
              f"{r['sec'] / n_tot:>9.1f}s{r['sec'] / base * 100:>7.0f}%")
    # miss 列表里是"没进 Top5 的题"。40 命中而 24 未中 = 砍池丢掉的
    lost = [q for q in res[24]["miss"] if q not in res[40]["miss"]]
    gained = [q for q in res[40]["miss"] if q not in res[24]["miss"]]
    if lost:
        print(f"\n  砍到 24 丢掉的题（{len(lost)}）：")
        for q in lost:
            print(f"    {q}")
    if gained:
        print(f"\n  砍到 24 反而多中的题（{len(gained)}）：")
        for q in gained:
            print(f"    {q}")


if __name__ == "__main__":
    main()
