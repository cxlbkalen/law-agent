# -*- coding: utf-8 -*-
"""动态重排的可行性分析：什么时候可以不走 cross-encoder。

现在的实现是无条件重排——不管什么问题都跑 40 候选条级打分，CPU 上 16.8s。
但如果某些查询 RRF 已经排对了，重排只是白花时间（甚至可能把对的排错）。

这里用已有缓存对比三个排序器（不重新跑模型）：
  RRF 顺序          —— 融合分数排序，cands 数组的原始顺序
  纯 cross-encoder  —— 只按相关性分数
  加规则            —— 位阶分档 + 条号加权（线上口径）

判据是否可靠，看三件事：
  1. 三个排序器的 Top1 / Top5 命中各是多少
  2. RRF Top5 与重排 Top5 的集合重合率 —— 集合不变说明重排只改顺序
  3. 哪些题"RRF 对、重排错"（重排有害）vs"RRF 错、重排对"（重排有用）
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.normpath(os.path.join(HERE, "..", "_generated", "rerank_scores.json"))


def topk_hit(items, k):
    return any(c["hit"] for c in items[:k])


def first_rank(items):
    for i, c in enumerate(items, 1):
        if c["hit"]:
            return i
    return None


def main():
    if not os.path.exists(CACHE):
        print("没有缓存，先跑 probe_rerank_order.py"); return
    data = json.load(open(CACHE, encoding="utf-8"))
    n = len(data)

    print("=" * 88)
    print(f"三个排序器对比｜{n} 题｜缓存来自 probe_rerank_order.py（池 40，条级打分）")
    print("=" * 88)

    rows = []
    for d in data:
        by_rrf = d["cands"]                                   # 原顺序 = RRF 顺序
        by_ce = sorted(d["cands"], key=lambda c: -c["score"])  # 纯分数
        rule_ids = set(d["rule_top5"])
        by_rule = [c for c in by_rrf if c["chunk_id"] in rule_ids]
        rows.append({
            "q": d["q"],
            "level": d["truth_level"],
            "rrf": by_rrf, "ce": by_ce, "rule": by_rule,
            "rule_hit": any(c["hit"] for c in by_rule),
        })

    stats = {}
    for name in ("rrf", "ce", "rule"):
        t1 = sum(1 for r in rows if r[name] and r[name][0]["hit"])
        t5 = sum(1 for r in rows if topk_hit(r[name], 5))
        stats[name] = (t1, t5)
        print(f"  {name:<6} Top1 {t1:>2}/{n}  Top5 {t5:>2}/{n}")

    print()
    print("=" * 88)
    print("集合重合：RRF Top5 vs 重排 Top5")
    print("=" * 88)
    same = 0
    overlaps = []
    for r in rows:
        a = {c["chunk_id"] for c in r["rrf"][:5]}
        b = {c["chunk_id"] for c in r["ce"][:5]}
        ov = len(a & b) / 5
        overlaps.append(ov)
        if ov == 1.0:
            same += 1
    print(f"  Top5 集合完全相同：{same}/{n}")
    print(f"  平均重合 {sum(overlaps) / len(overlaps) * 100:.0f}%"
          f"（100% = 重排只改顺序，不改给谁）")

    print()
    print("=" * 88)
    print("分歧题型：谁对谁错")
    print("=" * 88)
    print(f"  {'问题':<30}{'RRF名次':>8}{'重排名次':>9}  判定")
    harm = help_ = 0
    for r in rows:
        rr = first_rank(r["rrf"])
        rc = first_rank(r["ce"])
        tag = ""
        if rr and rr <= 5 and not (rc and rc <= 5):
            tag = "重排把它弄丢了"; harm += 1
        elif rc and rc <= 5 and not (rr and rr <= 5):
            tag = "重排救回来了"; help_ += 1
        elif rr and rc and rc < rr:
            tag = f"重排提了 {rr - rc} 名"
        elif rr and rc and rc > rr:
            tag = f"重排掉了 {rc - rr} 名"
        elif not rr and not rc:
            tag = "两边都没进池"
        m = lambda x: "-" if x is None else str(x)   # noqa: E731
        print(f"  {r['q'][:28]:<30}{m(rr):>8}{m(rc):>9}  {tag}")
    print(f"\n  重排有害 {harm} 题，重排有用 {help_} 题")

    print()
    print("=" * 88)
    print("按真值粒度看（条号级 vs 仅法规级）")
    print("=" * 88)
    for lvl in ("article", "law"):
        sub = [r for r in rows if r["level"] == lvl]
        if not sub:
            continue
        m = len(sub)
        a1 = sum(1 for r in sub if r["rrf"] and r["rrf"][0]["hit"])
        b1 = sum(1 for r in sub if r["ce"] and r["ce"][0]["hit"])
        a5 = sum(1 for r in sub if topk_hit(r["rrf"], 5))
        b5 = sum(1 for r in sub if topk_hit(r["ce"], 5))
        print(f"  {lvl:<8} n={m:<3} RRF Top1 {a1}/{m} Top5 {a5}/{m} ｜ "
              f"重排 Top1 {b1}/{m} Top5 {b5}/{m}")


if __name__ == "__main__":
    main()
