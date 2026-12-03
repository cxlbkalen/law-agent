# -*- coding: utf-8 -*-
"""统一口径对比：单路向量基线 vs 混合检索。

注意口径：命中判定只看「期望法规出现在结果标题」，
不把正文里引用法名算命中（原 eval_search.py 的宽松口径会虚高约 20 个百分点）。

用法:
  python eval_compare.py -k 5
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from search import search as base_search      # noqa: E402
from hybrid_search import HybridSearcher      # noqa: E402


def rank_of(hits, expects):
    for i, h in enumerate(hits, 1):
        for e in expects:
            if e in h["title"]:
                return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--file", default=os.path.join(HERE, "eval_questions.jsonl"))
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
    searcher = HybridSearcher()

    stats = {"基线(单路向量)": [0, 0], "混合(向量+BM25+条号)": [0, 0]}
    rows = []

    for item in qs:
        q, expects = item["q"], item["expect"]
        # 基线与混合都只看现行有效，口径才可比
        b = base_search(q, top=args.k, exclude_invalid=True)
        rb = rank_of(b, expects)
        _, h, _, _ = searcher.search(q, top=args.k)
        rh = rank_of(h, expects)
        rows.append((q, rb, rh))
        for key, r in (("基线(单路向量)", rb), ("混合(向量+BM25+条号)", rh)):
            stats[key][0] += 1 if r == 1 else 0
            stats[key][1] += 1 if r else 0

    n = len(qs)
    print(f"评测 {n} 个问题，top-{args.k}，口径：法规名须出现在标题\n")
    print(f"{'配置':<24}{'Top-1':>10}{'Top-k':>10}")
    print("─" * 46)
    for k, (t1, tk) in stats.items():
        print(f"{k:<24}{t1:>4}/{n:<5}{tk:>4}/{n:<5}  ({t1 / n * 100:.0f}% / {tk / n * 100:.0f}%)")

    print(f"\n{'问题':<32}{'基线':>6}{'混合':>6}   变化")
    print("─" * 60)
    for q, rb, rh in rows:
        def f(x):
            return "-" if x is None else str(x)
        if rb is None and rh is not None:
            mark = "↑ 新命中"
        elif rb is not None and rh is None:
            mark = "↓ 丢失"
        elif rb and rh:
            mark = "↑" if rh < rb else ("↓" if rh > rb else "=")
        else:
            mark = "="
        print(f"{q[:30]:<32}{f(rb):>6}{f(rh):>6}   {mark}")


if __name__ == "__main__":
    main()
