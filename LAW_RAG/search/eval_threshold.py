# -*- coding: utf-8 -*-
"""阈值扫描：用同一批重排分数，一次算完多个阈值下的表现。

重排是纯 CPU 的重活（30 条候选约 11 秒/query），每试一个阈值都重跑一遍太浪费。
这里把 18 个问题的重排分数只算一次，然后在内存里按不同阈值切片统计。

指标口径与 eval_rerank.py 一致：期望法规出现在结果标题即命中。

用法:
  python eval_threshold.py                  # 默认扫 0.20–0.60
  python eval_threshold.py --pool 30 -k 5
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher          # noqa: E402
from rerank import Reranker, _rank_key, _tier      # noqa: E402


def rank_of(items, expects):
    for i, it in enumerate(items, 1):
        row = it[1] if isinstance(it, tuple) else it
        for e in expects:
            if e in row["title"]:
                return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--granularity", choices=["chunk", "article"], default="article")
    ap.add_argument("--file", default=os.path.join(HERE, "eval_questions.jsonl"))
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
    n = len(qs)
    s = HybridSearcher()
    rk = Reranker(device=args.device)
    s.search("预热", top=1)
    rk.score("预热", [])

    # 第一遍：只算分，把每个问题"过阈值后的有序列表"缓存成 (分, 行) 并按分档排好
    cache, base_ranks, null_ranks = [], [], []
    for it in qs:
        q, exp = it["q"], it["expect"]
        _, cands, _, _ = s.search(q, top=args.pool)
        sc = rk.score(q, cands, granularity=args.granularity)
        ranked = sorted(zip(sc, cands),
                        key=lambda x: (_tier(x[1]["category"]), -_rank_key(*x)))
        cache.append((exp, ranked))
        base_ranks.append(rank_of(cands[:args.k], exp))
        null_ranks.append(rank_of(ranked[:args.k], exp))

    def run(th):
        t1 = tk = 0
        mrr = 0.0
        for exp, ranked in cache:
            keep = [x for x in ranked if x[0] >= th or x[1].get("_article_hit")][:args.k]
            r = rank_of(keep, exp)
            t1 += 1 if r == 1 else 0
            tk += 1 if r else 0
            mrr += 1 / r if r else 0
        return t1, tk, mrr / n

    print(f"评测 {n} 个问题｜pool={args.pool}｜top-{args.k}｜位阶分档已开\n")
    print(f"{'阈值':>6}{'Top-1':>12}{'Top-' + str(args.k):>12}{'MRR':>9}   说明")
    print("─" * 68)

    b1 = sum(1 for r in base_ranks if r == 1)
    bk = sum(1 for r in base_ranks if r)
    bm = sum(1 / r for r in base_ranks if r) / n
    print(f"{'无重排':>6}{b1:>4}/{n:<7}{bk:>4}/{n:<7}{bm:>8.3f}   RRF 直取")
    n1 = sum(1 for r in null_ranks if r == 1)
    nk = sum(1 for r in null_ranks if r)
    nm = sum(1 / r for r in null_ranks if r) / n
    print(f"{'不设':>6}{n1:>4}/{n:<7}{nk:>4}/{n:<7}{nm:>8.3f}   重排+分档，不截断")
    print("─" * 68)

    best = None
    for th in [x / 100 for x in range(20, 65, 5)]:
        t1, tk, mrr = run(th)
        score = (tk, t1, mrr)
        if best is None or score > best[0]:
            best = (score, th)
        print(f"{th:>6.2f}{t1:>4}/{n:<7}{tk:>4}/{n:<7}{mrr:>8.3f}")

    print("─" * 68)
    print(f"按 Top-{args.k} 命中优先，最优阈值约 {best[1]:.2f}")


if __name__ == "__main__":
    main()
