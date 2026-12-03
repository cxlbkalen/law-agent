# -*- coding: utf-8 -*-
"""重排诊断（续）：三个决定性对照。

1. 真答案的分数排名分布 —— 纯分数排序下，真答案排第几
2. 纯分数 Top5  vs  加规则（位阶分档 + 条号加权）Top5
   两者差多少，就等于"人工规则替 cross-encoder 兜了多少底"
3. 假阳性长什么样 —— 是完全无关（被字面词骗），还是同一部法的邻条（粒度问题）
   （这两者的修法完全不同）
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher, Filters   # noqa: E402
from rerank import Reranker, rerank_search          # noqa: E402
from eval_chain import hit                          # noqa: E402

CACHE = os.path.normpath(os.path.join(HERE, "..", "_generated", "rerank_scores.json"))


def dump():
    qs = [json.loads(l) for l in open(os.path.join(HERE, "eval_set.jsonl"),
                                      encoding="utf-8") if l.strip()]
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])
    out = []
    for item in qs:
        q, truth = item["q"], item["truth"]
        plan = s.rewriter.rewrite(q)
        f = Filters()
        if plan.regions:
            f.regions = list(plan.regions)
        _, cands, _, _ = s.search(q, top=40, filters=f)
        if not cands:
            continue
        scores = rk.score(q, cands, granularity="article")
        # 规则排序的结果（复用线上那条路，保证与最终输出一致）
        kept, _ = rerank_search(s, rk, q, top=5, pool=40, filters=f, cands=cands)
        out.append({
            "q": q,
            "truth_level": "article" if any(t.get("arts") for t in truth) else "law",
            "cands": [{
                "chunk_id": r["chunk_id"], "title": r["title"],
                "category": r["category"], "first_no": r.get("first_no"),
                "last_no": r.get("last_no"),
                "score": float(v), "hit": bool(hit(r, truth)),
            } for r, v in zip(cands, scores)],
            "rule_top5": [r["chunk_id"] for _v, r, _b in kept],
        })
        print(f"  {q[:24]}", flush=True)
    json.dump(out, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    return out


def analyse(data):
    print("\n" + "=" * 90)
    print("【A】真答案在纯分数排序下的名次")
    print("=" * 90)
    ranks, missing = [], 0
    for d in data:
        scored = sorted(d["cands"], key=lambda c: -c["score"])
        hits = [i for i, c in enumerate(scored, 1) if c["hit"]]
        if not hits:
            missing += 1
            continue
        ranks.append(hits[0])
    print(f"  有真答案的题 {len(ranks)}，真答案不在池内 {missing}")
    for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 10), (11, 40)):
        k = sum(1 for r in ranks if lo <= r <= hi)
        print(f"    排第 {lo}-{hi if hi < 40 else 40}：{k:>2} 题")
    print(f"  纯分数 Top1 命中 {sum(1 for r in ranks if r == 1)}，"
          f"Top5 命中 {sum(1 for r in ranks if r <= 5)}")

    print("\n" + "=" * 90)
    print("【B】纯分数排序 vs 加规则（位阶分档 + 条号加权）")
    print("=" * 90)
    pure5 = sum(1 for r in ranks if r <= 5)
    rule5 = 0
    for d in data:
        ids5 = set(d["rule_top5"])
        if any(c["hit"] and c["chunk_id"] in ids5 for c in d["cands"]):
            rule5 += 1
    n = len(data)
    print(f"  纯分数 Top5    {pure5}/{n}")
    print(f"  加规则后 Top5  {rule5}/{n}")
    print(f"  → 人工规则净贡献 {rule5 - pure5:+d} 题")

    print("\n" + "=" * 90
          )
    print("【C】假阳性性质：完全无关 vs 同法邻条")
    print("=" * 90)
    print(f"  {'问题':<26}{'排第1的（非真答案）':<30}{'分':>7}  {'性质'}")
    for d in data:
        scored = sorted(d["cands"], key=lambda c: -c["score"])
        truth_laws = {c["title"] for c in d["cands"] if c["hit"]}
        top = scored[0]
        if top["hit"]:
            continue
        kind = "同法邻条（粒度问题）" if top["title"] in truth_laws else "他法/他档（无关）"
        print(f"  {d['q'][:24]:<26}{top['title'][:28]:<30}{top['score']:>7.4f}  {kind}")

    print("\n" + "=" * 90)
    print("【D】只看条号级真值的题（排除 truth 仅到法规级的 4 题）")
    print("=" * 90)
    strict = [d for d in data if d["truth_level"] == "article"]
    if strict:
        ok = 0
        for d in strict:
            scored = sorted(d["cands"], key=lambda c: -c["score"])
            h = [i for i, c in enumerate(scored, 1) if c["hit"]]
            if h and h[0] <= 5:
                ok += 1
        t1 = sum(1 for d in strict
                 if sorted(d["cands"], key=lambda c: -c["score"])[0]["hit"])
        print(f"  {len(strict)} 题｜纯分数 Top1 {t1}/{len(strict)}｜"
              f"纯分数 Top5 {ok}/{len(strict)}")
        # 这些题的真答案分数 vs 假答案最高分
        gaps = []
        for d in strict:
            truth = [c["score"] for c in d["cands"] if c["hit"]]
            fake = [c["score"] for c in d["cands"] if not c["hit"]]
            if truth and fake:
                gaps.append(max(truth) - max(fake))
        if gaps:
            print(f"  真答案最高分 − 假答案最高分："
                  f"{sum(1 for g in gaps if g > 0)} 题为正，"
                  f"{sum(1 for g in gaps if g <= 0)} 题为负/持平")
            print(f"  分差中位数 {sorted(gaps)[len(gaps) // 2]:+.4f}")


if __name__ == "__main__":
    if os.path.exists(CACHE) and "--refresh" not in sys.argv:
        data = json.load(open(CACHE, encoding="utf-8"))
        print(f"复用缓存 {len(data)} 题（--refresh 重跑）")
    else:
        data = dump()
    analyse(data)
