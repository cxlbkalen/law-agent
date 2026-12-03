# -*- coding: utf-8 -*-
"""倒排侧前置过滤的 A/B：v1（先取池再筛） vs v2（条件下推 SQL）。

只测 BM25 这一路，把影响隔离出来：
  - 命中：条号级，答案是否进了 Top-K
  - 名额利用率：拿回的 K 条里有多少条真的通过了元数据过滤
    （v1 下 K 可能远大于实际合格数，但利用率能反映池子被浪费的程度）
  - 延迟
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher, Filters   # noqa: E402
from eval_chain import hit, rows_of                # noqa: E402


def run(s, plan, f, k):
    t = time.perf_counter()
    hits = s.bm25_recall(plan.topics, f, k=k)
    dt = (time.perf_counter() - t) * 1000
    return hits, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=30)
    ap.add_argument("--categories", default="",
                    help="强制类别过滤，逗号分隔，如「法律」或「法律,行政法规」。"
                         "严条件下 v1 会把名额浪费在不合格行上")
    ap.add_argument("--file", default=os.path.join(HERE, "eval_set.jsonl"))
    args = ap.parse_args()
    cats = [c.strip() for c in args.categories.split(",") if c.strip()]

    qs = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
    s = HybridSearcher()
    print(f"FTS 索引 schema v2 = {s._fts_meta_ok()}")

    res = {"v1": [], "v2": []}
    detail = []
    for item in qs:
        q, truth = item["q"], item["truth"]
        plan = s.rewriter.rewrite(q)
        f = Filters()
        if plan.regions:
            f.regions = list(plan.regions)
        if cats:
            f.categories = cats

        s.use_fts_pushdown = False
        h1, t1 = run(s, plan, f, args.k)
        s.use_fts_pushdown = True
        h2, t2 = run(s, plan, f, args.k)

        r1 = rows_of(s, h1)
        r2 = rows_of(s, h2)
        ok1 = any(hit(r, truth) for r in r1)
        ok2 = any(hit(r, truth) for r in r2)
        rk1 = next((i for i, r in enumerate(r1, 1) if hit(r, truth)), None)
        rk2 = next((i for i, r in enumerate(r2, 1) if hit(r, truth)), None)

        res["v1"].append((ok1, len(h1), t1))
        res["v2"].append((ok2, len(h2), t2))
        detail.append((q, len(h1), len(h2), rk1, rk2, t1, t2, ok1, ok2))

    n = len(qs)
    print()
    print("=" * 84)
    print(f"{'问题':<30}{'v1条数':>7}{'v2条数':>7}{'v1名次':>7}{'v2名次':>7}"
          f"{'v1ms':>7}{'v2ms':>7}")
    print("─" * 84)
    for q, l1, l2, rk1, rk2, t1, t2, ok1, ok2 in detail:
        m = lambda x: "-" if x is None else str(x)   # noqa: E731
        flag = ""
        if ok2 and not ok1:
            flag = "  ← v2 救回"
        elif ok1 and not ok2:
            flag = "  ← v2 丢失"
        print(f"{q[:28]:<30}{l1:>7}{l2:>7}{m(rk1):>7}{m(rk2):>7}"
              f"{t1:>7.0f}{t2:>7.0f}{flag}")

    print("─" * 84)
    for tag in ("v1", "v2"):
        ok = sum(1 for r in res[tag] if r[0])
        cnt = statistics.mean(r[1] for r in res[tag])
        ms = statistics.mean(r[2] for r in res[tag])
        print(f"{tag}: 召回命中 {ok}/{n} ({ok / n * 100:.0f}%)  "
              f"平均返回 {cnt:.0f} 条  平均 {ms:.0f} ms")

    gain = sum(1 for r in res["v2"] if r[0]) - sum(1 for r in res["v1"] if r[0])
    print(f"\n净增 {gain:+d} 题")


if __name__ == "__main__":
    main()
