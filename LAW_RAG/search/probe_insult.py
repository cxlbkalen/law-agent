# -*- coding: utf-8 -*-
"""查「侮辱诽谤他人构成什么罪」：真答案（刑法 246 条）已进融合池第 40 名，
重排后却没了。看它到底是被阈值切掉，还是被位阶/条号加权压下去。"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, rerank_search, split_articles, TIER_NATIONAL

Q = "侮辱诽谤他人构成什么罪"
TRUTH = {"law": "刑法", "arts": [246]}

s = HybridSearcher()
rk = Reranker()
rk.score("预热", [])

plan = s.rewriter.rewrite(Q)
print("topics:", plan.topics)
print("laws:", plan.laws, "| articles:", plan.articles, "| shape:", plan.shape)
f = Filters()
if plan.regions:
    f.regions = list(plan.regions)

_, pool, _, _ = s.search(Q, top=40, filters=f)
print(f"\n融合池 {len(pool)} 条")


def is_truth(row):
    if TRUTH["law"] not in row["title"]:
        return False
    fn, ln = row.get("first_no"), row.get("last_no")
    return fn is not None and ln is not None and fn <= 246 <= ln


pos = [i for i, r in enumerate(pool, 1) if is_truth(r)]
print("真答案在池内名次:", pos)

scores = rk.score(Q, pool, granularity="article")
print("\n重排 Top10（含真答案）")
order = sorted(range(len(pool)), key=lambda i: -scores[i])
for rank, i in enumerate(order[:10], 1):
    r = pool[i]
    mark = "  ★真答案" if is_truth(r) else ""
    print(f"  {rank:>2} 分 {scores[i]:.4f}  {r['title'][:26]:<28}"
          f" 第{r.get('first_no')}-{r.get('last_no')}条  {r['category']}{mark}")

ti = next((i for i in order if is_truth(pool[i])), None)
if ti is not None:
    r = pool[ti]
    print(f"\n真答案：分数 {scores[ti]:.4f}｜重排名次 {order.index(ti)+1}｜"
          f"阈值 0.55 {'通过' if scores[ti] >= 0.55 else '未过'}")
    segs = split_articles(r["text"])
    print(f"切片拆出 {len(segs)} 段，逐段分：")
    ss = rk.score(Q, [dict(r, text=t) for t, _ in segs], granularity="none") if segs else []
    for (t, no), sc in zip(segs, ss):
        print(f"   {sc:.4f}  第{no}条  {t[:40]}")
