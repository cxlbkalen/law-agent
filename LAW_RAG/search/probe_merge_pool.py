# -*- coding: utf-8 -*-
"""验证"合并候选池"能不能同时保住两半。

`probe_composite.py` 的结论：整句覆盖 1/6 半，拆开检索覆盖 3/6 半——拆开确实��好，
但**拆开会丢掉整句召回的正确答案**（「离婚时房子怎么分」那半拆开后反而召不回 1087）。
两半不是互相替代，是各自看到了一部分。

所以假设 H2：**整句的候选池 ∪ 各事实段的候选池**，再统一重排一次，能覆盖两半。
  整句负责它本来就对的那半（保住，不重复劳动）
  事实段负责补它缺的那半（补召回，不改写、不改权重）

这一轮只改「送重排的候选集」，不改召回算法、不改融合权重——变量单一。

配比也测三档，因为池子大小固定 40，整句与事实段怎么分名额会直接影响结果：
  A 整句 30 + 两半各 5
  B 整句 24 + 两半各 8
  C 整句 20 + 两半各 10

用法:
  python probe_merge_pool.py
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from rerank import Reranker, rerank_search            # noqa: E402
from eval_chain import hit                            # noqa: E402
from artnum import articles as parse_articles         # noqa: E402
from probe_composite import COMPOUND                  # noqa: E402
from compound import split                            # noqa: E402

POOL = 40
CONFIGS = [("A 整句30+各5", 30, 5), ("B 整句24+各8", 24, 8), ("C 整句20+各10", 20, 10)]


def covers(rows, truth):
    return any(hit(r, truth) for r in rows)


def got_of(rows, truth):
    out = []
    for r in rows:
        for t in truth:
            if not hit(r, [t]):
                continue
            nos = [n for _, n, _ in parse_articles(r.get("text") or "")]
            for a in t.get("arts") or []:
                if a in nos:
                    tag = f"第{a}条"
                    if tag not in out:
                        out.append(tag)
    return out


def recall(s, q, k):
    f = Filters()
    _, hits, _, _ = s.search(q, top=k, filters=f)
    return hits


def main():
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    tot = {name: 0 for name, _, _ in CONFIGS}
    n_halves = 0

    for item in COMPOUND:
        q = item["q"]
        facts = split(q)
        print("\n" + "=" * 92)
        print(f"{q}")
        print(f"  拆出事实段 {facts}")
        print("=" * 92)

        base = recall(s, q, POOL)
        for name, k_whole, k_each in CONFIGS:
            merged, seen = [], set()
            # 整句先占位，保住它本来就对的那半
            cand = list(base[:k_whole])
            # 每个事实段补自己的前 k 条
            for fq in facts:
                cand.extend(recall(s, fq, k_each))
            for r in cand:
                cid = r.get("chunk_id")
                if cid in seen:
                    continue
                seen.add(cid)
                merged.append(r)
                if len(merged) >= POOL:
                    break

            kept, _ = rerank_search(s, rk, q, top=5, pool=POOL, filters=Filters(),
                                    cands=merged)
            rows = [k[1] for k in kept]
            marks, n_ok = [], 0
            for half_q, truth in item["halves"]:
                ok = covers(rows, truth)
                n_ok += ok
                g = got_of(rows, truth)
                marks.append(f"{'有' if ok else '缺'} {half_q[:14]}"
                             + (f"({'、'.join(g)})" if g else ""))
            tot[name] += n_ok
            if name == CONFIGS[0][0]:
                n_halves += len(item["halves"])
            print(f"  {name:<16} 池 {len(merged):>2} 条 → 覆盖 {n_ok}/2  "
                  + " ｜ ".join(marks))

    print("\n" + "=" * 92)
    print(f"合计（{n_halves} 半）：")
    for name, _, _ in CONFIGS:
        print(f"  {name:<16} {tot[name]}/{n_halves} 半")
    print(f"  对照：整句  1/{n_halves}   │ 纯拆开 3/{n_halves}（见 probe_composite.py）")
    print("=" * 92)


if __name__ == "__main__":
    main()
