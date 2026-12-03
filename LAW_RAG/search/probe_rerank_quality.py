# -*- coding: utf-8 -*-
"""重排质量诊断：分数到底有没有区分力。

不是看命中率（那是整条链的指标），而是拆开看 cross-encoder 的分数本身：
  1. 真答案 vs 非答案的分数分布 —— 如果两组几乎重叠，阈值和排序都失去意义
  2. 分数饱和 —— bge-reranker 对同领域中文普遍给高分，0.99 可能毫无信息量
  3. 位阶偏置 —— 如果地方法规的均分系统性高于法律，那"90.5% 地方法规吃光名额"
     就不只是配额问题，模型本身在偏
  4. 引导段未参与打分 —— 有多少高分切片其实靠的是没有条号的那一段

输出用于判断"重排的主要问题在哪"，不做修改。
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher, Filters   # noqa: E402
from rerank import Reranker, split_articles         # noqa: E402
from eval_chain import hit                          # noqa: E402
from artnum import ART_RE, is_reference             # noqa: E402


def auc(pos, neg):
    """Mann-Whitney U → AUC。0.5 = 完全不可分，1.0 = 完美分离。"""
    if not pos or not neg:
        return None
    allv = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    allv.sort()
    ranks, i = {}, 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    rsum = sum(ranks[k] for k, (v, y) in enumerate(allv) if y == 1)
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def leading_prefix(text):
    if not text:
        return ""
    marks = [m for m in ART_RE.finditer(text) if not is_reference(text, m.start())]
    return text[:marks[0].start()].strip() if marks else ""


def main():
    qs = [json.loads(l) for l in open(os.path.join(HERE, "eval_set.jsonl"),
                                      encoding="utf-8") if l.strip()]
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    all_pos, all_neg = [], []
    per_q = []
    by_cat = {}
    sat = {"n": 0, "ge90": 0, "ge95": 0, "ge99": 0,
           "ge99_pos": 0, "ge99_neg": 0}
    prefix_cases = []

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

        pos, neg = [], []
        for r, v in zip(cands, scores):
            is_pos = hit(r, truth)
            (pos if is_pos else neg).append(v)
            all_pos.append(v) if is_pos else all_neg.append(v)
            c = by_cat.setdefault(r["category"], [])
            c.append((v, is_pos))
            sat["n"] += 1
            if v >= 0.90:
                sat["ge90"] += 1
            if v >= 0.95:
                sat["ge95"] += 1
            if v >= 0.99:
                sat["ge99"] += 1
                sat["ge99_pos" if is_pos else "ge99_neg"] += 1

            # 高分切片靠的是不是"没有条号的那一段"
            if v >= 0.9 and not r.get("_best_seg"):
                pre = leading_prefix(r.get("text") or "")
                if len(pre) >= 30:
                    prefix_cases.append((q, r.get("chunk_id"), v, len(pre)))

        best = max(scores) if scores else 0
        top1 = cands[scores.index(best)] if scores else None
        top1_ok = bool(top1 and hit(top1, truth))
        best_pos = max(pos) if pos else None
        # 真答案被多少条非答案压在下面
        above = sum(1 for v in neg if best_pos is not None and v > best_pos)
        per_q.append((q, top1_ok, best_pos, max(neg) if neg else None, above,
                      len(pos)))

    n = len(per_q)
    print("=" * 92)
    print(f"重排分数诊断｜{n} 题 × 池 40｜条级打分（granularity=article）")
    print("=" * 92)

    a = auc(all_pos, all_neg)
    print(f"\n【1】区分力")
    print(f"  真答案 {len(all_pos)} 条  均分 {statistics.mean(all_pos):.4f}  "
          f"中位 {statistics.median(all_pos):.4f}")
    print(f"  非答案 {len(all_neg)} 条  均分 {statistics.mean(all_neg):.4f}  "
          f"中位 {statistics.median(all_neg):.4f}")
    print(f"  AUC = {a:.4f}" if a else "  AUC 无法计算（某组为空）")
    if a:
        verdict = ("完美/极强" if a >= 0.95 else "强" if a >= 0.85
                   else "中等" if a >= 0.7 else "弱" if a >= 0.6 else "几乎不可分")
        print(f"  → 区分力 {verdict}"
              f"（AUC 0.5 等于抛硬币，0.85 以上才算能用来排序）")

    print(f"\n【2】分数饱和（同领域中文上 bge-reranker 的通病）")
    for k, lab in (("ge90", "≥0.90"), ("ge95", "≥0.95"), ("ge99", "≥0.99")):
        print(f"  {lab}  {sat[k]:>4}/{sat['n']}  {sat[k] / sat['n'] * 100:5.1f}%")
    if sat["ge99"]:
        print(f"  ≥0.99 里真答案 {sat['ge99_pos']} 条 / 非答案 {sat['ge99_neg']} 条"
              f"  → 这一档的精确率 {sat['ge99_pos'] / sat['ge99'] * 100:.0f}%")

    print(f"\n【3】位阶偏置（均分按 category）")
    for cat, vs in sorted(by_cat.items(), key=lambda x: -len(x[1])):
        sc = [v for v, _ in vs]
        pr = sum(1 for _, p in vs if p)
        print(f"  {cat:<8} n={len(vs):<4} 均分 {statistics.mean(sc):.4f}  "
              f"≥0.90 {sum(1 for v in sc if v >= 0.9) / len(sc) * 100:5.1f}%  "
              f"真答案 {pr}")

    print(f"\n【4】Top1 精度与「被压」情况")
    t1 = sum(1 for _, ok, *_ in per_q if ok)
    print(f"  池内最高分就是真答案：{t1}/{n} ({t1 / n * 100:.0f}%)")
    worse = [(q, bp, mn, ab) for q, ok, bp, mn, ab, _ in per_q
             if not ok and bp is not None]
    if worse:
        print(f"  最高分不是真答案的题里，真答案被几条非答案压住：")
        for q, bp, mn, ab in worse:
            print(f"    {q[:24]:<26} 真 {bp:.4f}  假最高 {mn:.4f}  被 {ab} 条压住")

    print(f"\n【5】高分靠引导段（没有条号的那一段，重排从不给它单独打分）")
    print(f"  ≥0.90 且 _best_seg 缺失、引导段≥30 字的切片：{len(prefix_cases)} 条")
    for q, cid, v, pl in prefix_cases[:8]:
        print(f"    {v:.4f}  {cid}  引导段 {pl} 字  ← {q[:18]}")

    print(f"\n【6】逐题")
    print(f"  {'问题':<28}{'Top1对':>7}{'真最高':>9}{'假最高':>9}{'被压条数':>9}{'真答案数':>9}")
    for q, ok, bp, mn, ab, np_ in per_q:
        f2 = lambda x: f"{x:.4f}" if isinstance(x, float) else "-"   # noqa: E731
        print(f"  {q[:26]:<28}{'✓' if ok else '✗':>7}{f2(bp):>9}{f2(mn):>9}"
              f"{ab:>9}{np_:>9}")


if __name__ == "__main__":
    main()
