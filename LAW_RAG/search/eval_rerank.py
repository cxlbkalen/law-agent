# -*- coding: utf-8 -*-
"""重排前后对照评测。

比较三种配置在同一批评测问题上的表现：
  A. 混合 RRF 直接取 Top-k（无重排）
  B. 混合 RRF Top-pool → cross-encoder 重排 → 阈值过滤 → Top-k
  C. 混合 RRF Top-pool → cross-encoder 重排 → 不设阈值 → Top-k
     （C 用来分离"重排排序能力"与"阈值截断"各自的贡献。如果 C 明显好于 B，
       说明阈值卡掉了本该命中的结果；如果 B 好于 C，说明阈值在有效去噪。）

指标：
  Top-1 / Top-k 命中率 —— 期望法规是否出现在结果的标题里
  MRR —— 期望法规第一次出现的名次的倒数均值，衡量排序质量而不是"有没有"

注意：评测集只有 18 条，差一条就是 5.6 个百分点，数字只用于看方向，不能当精确定论。

用法:
  python eval_rerank.py            # 完整跑 A/B/C
  python eval_rerank.py -k 5 --pool 30
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher   # noqa: E402
from rerank import Reranker, rerank_search  # noqa: E402


def rank_of(hits, expects):
    """期望法规第一次出现在第几名。hits 可以是 dict 列表或 (score, row) 列表。"""
    for i, h in enumerate(hits, 1):
        row = h[1] if isinstance(h, tuple) else h
        for e in expects:
            if e in row["title"]:
                return i
    return None


def summarize(name, ranks, n):
    t1 = sum(1 for r in ranks if r == 1)
    tk = sum(1 for r in ranks if r)
    mrr = sum(1 / r for r in ranks if r) / n
    return name, t1, tk, mrr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--file", default=os.path.join(HERE, "eval_questions.jsonl"))
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
    n = len(qs)

    s = HybridSearcher()
    rk = Reranker(device=args.device)

    # 预热，把模型加载和首块 HNSW 页读进内存的时间排除在计时外
    s.search("预热", top=1)
    rk.score("预热", [])

    names = [f"A 混合RRF直取Top{args.k}",
             f"B 重排Top{args.k}@{args.threshold}",
             f"C 重排Top{args.k}无阈值"]
    ranks = {k: [] for k in names}
    per_q = []
    t_rerank = 0.0
    n_cand = 0

    for item in qs:
        q, expects = item["q"], item["expect"]

        _, cands, _, _ = s.search(q, top=args.pool)          # 三种配置共用同一批候选
        n_cand += len(cands)

        t0 = time.time()
        kept_b, info_b = rerank_search(s, rk, q, top=args.k, pool=args.pool,
                                       threshold=args.threshold, cands=cands)
        t_rerank += time.time() - t0
        kept_c = info_b["ranked"][:args.k]   # 同一批分数，不设阈值

        ranks[names[0]].append(rank_of(cands[:args.k], expects))
        ranks[names[1]].append(rank_of(kept_b, expects))
        ranks[names[2]].append(rank_of(kept_c, expects))
        per_q.append((q, expects, ranks[names[0]][-1], ranks[names[1]][-1],
                      ranks[names[2]][-1], info_b["n_pass"]))

    print(f"评测 {n} 个问题｜pool={args.pool}｜阈值={args.threshold}｜"
          f"平均候选 {n_cand / n:.0f} 条")
    print(f"重排耗时均值 {t_rerank / n:.2f}s/query（含一次重复召回，实际更低）\n")
    print(f"{'配置':<26}{'Top-1':>12}{'Top-' + str(args.k):>12}{'MRR':>9}")
    print("─" * 60)
    for k in names:
        nm, t1, tk, mrr = summarize(k, ranks[k], n)
        print(f"{nm:<26}{t1:>4}/{n:<7}{tk:>4}/{n:<7}{mrr:>8.3f}")

    print(f"\n{'问题':<30}{'A':>5}{'B':>5}{'C':>5}{'过阈值':>8}")
    print("─" * 58)
    for q, exp, ra, rb, rc, npass in per_q:
        f = lambda x: "-" if x is None else str(x)   # noqa: E731
        flag = ""
        if ra and not rb:
            flag = "  ← 阈值过严漏掉"
        elif rb and ra and rb < ra:
            flag = "  ← 重排提升"
        print(f"{q[:28]:<30}{f(ra):>5}{f(rb):>5}{f(rc):>5}{npass:>8}{flag}")


if __name__ == "__main__":
    main()
