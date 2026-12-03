# -*- coding: utf-8 -*-
"""消融评测：对比 纯向量 / 加BM25 / 全开(含条号直查) 三种配置的命中率。

同一个模型实例内跑，避免重复加载，对比也公平。

用法:
  python eval_hybrid.py -k 5
  python eval_hybrid.py -k 5 --show-miss      # 打印未命中明细
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher  # noqa: E402


def rank_of(hits, expects):
    """返回期望法规首次出现的名次，未出现返回 None。"""
    for i, h in enumerate(hits, 1):
        for e in expects:
            if e in h["title"]:
                return i
    return None


CONFIGS = [
    ("纯向量",        dict(use_bm25=False, use_exact=False)),
    ("向量+BM25",     dict(use_bm25=True,  use_exact=False)),
    ("全开(含条号)",  dict(use_bm25=True,  use_exact=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--show-miss", action="store_true")
    ap.add_argument("--file", default=os.path.join(HERE, "eval_questions.jsonl"))
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
    print(f"评测 {len(qs)} 个问题，top-{args.k}\n")
    searcher = HybridSearcher()

    tally = {name: {"top1": 0, "topk": 0} for name, _ in CONFIGS}
    detail = []

    for item in qs:
        q, expects = item["q"], item["expect"]
        row = {"q": q, "note": item.get("note", ""), "ranks": {}}
        for name, kw in CONFIGS:
            _, hits, _ = searcher.search(q, top=args.k, **kw)
            r = rank_of(hits, expects)
            row["ranks"][name] = r
            if r == 1:
                tally[name]["top1"] += 1
            if r:
                tally[name]["topk"] += 1
        detail.append(row)

    # 汇总
    n = len(qs)
    print(f"{'配置':<14}{'Top-1':>10}{'Top-%d' % args.k:>10}")
    print("─" * 38)
    for name, _ in CONFIGS:
        t = tally[name]
        print(f"{name:<14}{t['top1']:>4}/{n:<5}{t['topk']:>4}/{n:<5}"
              f"  ({t['top1'] / n * 100:.0f}% / {t['topk'] / n * 100:.0f}%)")

    # 逐条
    print(f"\n{'问题':<34}{'纯向量':>8}{'+BM25':>8}{'全开':>8}")
    print("─" * 60)
    for row in detail:
        cells = []
        for name, _ in CONFIGS:
            r = row["ranks"][name]
            cells.append("-" if r is None else str(r))
        print(f"{row['q'][:32]:<34}{cells[0]:>8}{cells[1]:>8}{cells[2]:>8}")

    if args.show_miss:
        print("\n未命中明细（全开配置）：")
        for row in detail:
            if row["ranks"]["全开(含条号)"] is None:
                print(f"  ✗ {row['q']}   期望 {row['note']}")


if __name__ == "__main__":
    main()
