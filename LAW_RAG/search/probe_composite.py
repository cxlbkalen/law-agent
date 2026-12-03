# -*- coding: utf-8 -*-
"""复合问题：一句话问两件事，现在只答一半——先量，再决定怎么改。

假设 H：整句检索时，向量/BM25 只对准"更像"的那一半，另一半被挤出 Top5；
       而把两半拆开分别检索，每半都能进 Top5。
如果 H 成立，解法就是"拆开检索、按子问题分配名额"；如果不成立（拆开也召不回），
那问题在召回本身，拆解救不了，先别改架构。

每个问题给两半，各带条号级真值。三个指标：
  整句 Top5 覆盖几半   —— 现状
  拆开后各半 Top5 覆盖 —— 上限（拆解能做到什么程度）
  缺的那半卡在哪      —— 池内有没有（有=重排漏，没有=召回漏）

用法:
  python probe_composite.py
  python probe_composite.py --only 0
"""
import argparse
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from rerank import Reranker, rerank_search            # noqa: E402
from context import build_context                     # noqa: E402
from eval_chain import hit                            # noqa: E402

# 每一半：单独成句的问法 + 条号级真值
COMPOUND = [
    {
        "q": "离婚时房子怎么分，孩子归谁",
        "halves": [
            ("离婚时夫妻共同财产怎么分割",
             [{"law": "民法典", "arts": [1087]}]),
            ("离婚后孩子由谁抚养",
             [{"law": "民法典", "arts": [1084]}]),
        ],
    },
    {
        "q": "公司拖欠工资还把我辞退了，能要什么",
        "halves": [
            ("公司拖欠工资不发怎么办",
             [{"law": "劳动合同法", "arts": [85]}]),
            ("公司违法辞退员工要赔多少",
             [{"law": "劳动合同法", "arts": [87]}]),
        ],
    },
    {
        "q": "买的房子漏水又有质量问题，能退吗",
        "halves": [
            ("房屋质量不合格可以要求修复赔偿吗",
             [{"law": "民法典", "arts": [617, 582]}]),
            ("买卖合同目的不能实现可以解除吗",
             [{"law": "民法典", "arts": [563, 610]}]),
        ],
    },
]


def covered(rows, truth):
    """truth 里的条号，有几条落在这批结果里。"""
    return any(hit(r, truth) for r in rows)


def describe(rows, truth):
    """命中的是哪个法+条，用于打印。"""
    from artnum import articles as parse_articles
    out = []
    for r in rows:
        for t in truth:                 # truth 是 [{"law":..,"arts":[..]}]，hit 收整个列表
            if not hit(r, [t]):
                continue
            nos = [n for _, n, _ in parse_articles(r.get("text") or "")]
            for a in t.get("arts") or []:
                if a in nos:
                    tag = f"{r.get('title','')[:20]}第{a}条"
                    if tag not in out:
                        out.append(tag)
    return out


def run(s, rk, q, top=5, pool=40):
    f = Filters()
    _, cands, _, _ = s.search(q, top=pool, filters=f)
    kept, info = rerank_search(s, rk, q, top=top, pool=pool, filters=f, cands=cands)
    rows = [k[1] for k in kept]
    pool_rows = [c[1] if isinstance(c, tuple) else c for c in cands]
    return rows, pool_rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    idx = range(len(COMPOUND)) if args.only is None else [args.only]
    tot_whole = tot_split = 0

    for i in idx:
        item = COMPOUND[i]
        q = item["q"]
        print("\n" + "=" * 92)
        print(f"【{i}】{q}")
        print("=" * 92)

        plan = s.rewriter.rewrite(q)
        print(f"  改写 topics={plan.topics}")

        rows, pool_rows, info = run(s, rk, q, top=args.top)
        print(f"\n  现状：整句检索，Top{args.top} 共 {len(rows)} 条")
        n_ok = 0
        for half_q, truth in item["halves"]:
            ok = covered(rows, truth)
            n_ok += ok
            mark = "有" if ok else "缺"
            got = describe(rows, truth)
            in_pool = covered(pool_rows, truth)
            print(f"    [{mark}] {half_q:<26} 真值 {truth[0]['law']}"
                  f"第{'/'.join(map(str, truth[0]['arts']))}条"
                  f"  {'命中 ' + '、'.join(got) if got else '未进 Top' + str(args.top)}"
                  f"   {'（池内有）' if in_pool else '（池内也没有）'}")
        print(f"    → 整句覆盖 {n_ok}/2 半")
        tot_whole += n_ok

        print(f"\n  拆开：每半单独检索")
        n_split = 0
        for half_q, truth in item["halves"]:
            hrows, hpool, _ = run(s, rk, half_q, top=args.top)
            ok = covered(hrows, truth)
            n_split += ok
            got = describe(hrows, truth)
            print(f"    [{'有' if ok else '缺'}] {half_q:<26} "
                  f"{'命中 ' + '、'.join(got) if got else '未进 Top' + str(args.top)}")
        print(f"    → 拆开覆盖 {n_split}/2 半")
        tot_split += n_split

    print("\n" + "=" * 92)
    print(f"合计：整句 {tot_whole}/{len(list(idx)) * 2} 半   拆开 {tot_split}/{len(list(idx)) * 2} 半")
    print("=" * 92)


if __name__ == "__main__":
    main()
