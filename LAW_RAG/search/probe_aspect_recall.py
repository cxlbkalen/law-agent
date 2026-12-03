# -*- coding: utf-8 -*-
"""子问题单独召回，**不重排**，能不能命中真值。

`probe_merge_pool.py` 证明合并池重排无效（合计 1/6，跟整句持平）——因为重排的
query 还是整句，cross-encoder 仍把"只覆盖一半"的条文判低分。而 `probe_composite.py`
里拆开检索能到 3/6，靠的是**拿子问题当 query 去重排**。

于是有两个成本档：
  便宜档：子问题只做召回（RRF 分），直接取前 k 条 —— +0.25s/子问题
  贵档  ：子问题也走重排（top=2, pool=20）—— +8s/子问题

先测便宜档够不够。如果纯召回的 top1/top3 就能拿到真值，那补充证据就不必付重排的钱。

用法:
  python probe_aspect_recall.py
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from eval_chain import hit                            # noqa: E402
from artnum import articles as parse_articles         # noqa: E402
from probe_composite import COMPOUND                  # noqa: E402
from compound import split                            # noqa: E402

KS = (1, 3, 5, 8)


def rank_of(rows, truth):
    """真值第一次出现的名次（1-based），没出现返回 0。"""
    for i, r in enumerate(rows, 1):
        if hit(r, truth):
            return i
    return 0


def which_art(row, truth):
    nos = [n for _, n, _ in parse_articles(row.get("text") or "")]
    for t in truth:
        if hit(row, [t]):
            for a in t.get("arts") or []:
                if a in nos:
                    return f"第{a}条"
    return ""


def main():
    s = HybridSearcher()
    print(f"{'子问题':<30}{'召回条数':>6}" + "".join(f"{f'@top{k}':>7}" for k in KS)
          + "   命中的条")
    print("-" * 104)

    stats = {k: 0 for k in KS}
    n = 0
    for item in COMPOUND:
        print(f"\n【{item['q']}】")
        for fq, truth in item["halves"]:
            f = Filters()
            _, hits, _, _ = s.search(fq, top=max(KS), filters=f)
            n += 1
            rk = rank_of(hits, truth)
            for k in KS:
                if rk and rk <= k:
                    stats[k] += 1
            mark = " ".join(f"{'✓' if (rk and rk <= k) else '✗':>6}" for k in KS)
            got = which_art(hits[rk - 1], truth) if rk else ""
            print(f"  {fq:<28}{len(hits):>6}{mark}   {f'第{rk}名 {got}' if rk else '未命中'}")

    print("\n" + "-" * 104)
    print(f"子问题共 {n} 个，纯召回（不重排）命中率：")
    for k in KS:
        print(f"  @top{k:<3}{stats[k]:>3}/{n}  ({stats[k] / n * 100:.0f}%)")
    print("\n对照：拆开后走重排 top5 = 3/6（probe_composite.py）")


if __name__ == "__main__":
    main()
