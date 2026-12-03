# -*- coding: utf-8 -*-
"""链路体检：18 题评测没覆盖的三个维度。

1. **拒答** 库外的常识问题能不能老实说"没有"，而不是硬凑几条法条
   —— 法律场景里，硬凑比不答危险得多
2. **复合问题** 一句话同时问两件事时，能不能两件都召回到
   （18 题全是单点问题，这一格是空的）
3. **延迟分解** 编码 / 召回 / 融合 / 重排 各占多少，看瓶颈在哪
"""
import sys
import time

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, rerank_search
from context import build_context

# 库里绝对没有的：常识、其他领域、私人问题
OUT_OF_SCOPE = [
    "如何申请美国旅游签证",
    "股票开户需要什么条件",
    "感冒发烧吃什么药",
    "我的狗叫什么名字",
    "怎么用 Python 读一个 csv 文件",
]

# 一句话里两件事
COMPOUND = [
    ("离婚时房子怎么分，孩子归谁", ["民法典"]),
    ("公司拖欠工资还把我辞退了，能要什么", ["劳动合同法"]),
    ("买的房子漏水又有质量问题，能退吗", ["民法典"]),
]


def main():
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    print("=" * 84)
    print("【1】拒答：库里没有的问题，会不会硬凑")
    print("=" * 84)
    print(f"  {'问题':<30}{'候选':>5}{'过阈值':>7}{'进上下文':>8}  判定")
    bad = 0
    for q in OUT_OF_SCOPE:
        f = Filters()
        _, cands, _, _ = s.search(q, top=40, filters=f)
        kept, info = rerank_search(s, rk, q, top=5, pool=40, filters=f, cands=cands)
        pack = build_context(kept, conn=s._con())
        n = len(pack.clauses)
        verdict = "正确拒答" if n == 0 else f"硬凑 {n} 条"
        if n:
            bad += 1
            tops = [f"{c.law[:12]}第{c.label}" for c in pack.clauses[:2]]
            verdict += "  " + "、".join(tops)
        print(f"  {q:<30}{len(cands):>5}{info['n_pass']:>7}{n:>8}  {verdict}")
    print(f"\n  → {len(OUT_OF_SCOPE)} 题域外问题，硬凑 {bad} 题")

    print()
    print("=" * 84)
    print("【2】复合问题：一句话问两件事")
    print("=" * 84)
    for q, expect in COMPOUND:
        f = Filters()
        plan = s.rewriter.rewrite(q)
        _, cands, _, _ = s.search(q, top=40, filters=f)
        kept, _ = rerank_search(s, rk, q, top=5, pool=40, filters=f, cands=cands)
        pack = build_context(kept, conn=s._con())
        laws = [c.law for c in pack.clauses]
        print(f"\n  {q}")
        print(f"    改写 topics={plan.topics}")
        print(f"    上下文 {len(pack.clauses)} 条：")
        for i, c in enumerate(pack.clauses, 1):
            print(f"      [{i}] {c.law[:30]} {c.label}  ({c.category})")
        missing = [law for law in expect if not any(law in l for l in laws)]
        print(f"    期望覆盖 {expect} → {'缺 ' + str(missing) if missing else '都覆盖到'}")

    print()
    print("=" * 84)
    print("【3】延迟分解（单次查询，3 次取均值）")
    print("=" * 84)
    Q = "买到假冒伪劣商品可以要求几倍赔偿"
    rows = []
    for _ in range(3):
        t0 = time.perf_counter()
        plan = s.rewriter.rewrite(Q)
        t1 = time.perf_counter()
        f = Filters()
        _, cands, _, _ = s.search(Q, top=40, filters=f)
        t2 = time.perf_counter()
        kept, _ = rerank_search(s, rk, Q, top=5, pool=40, filters=f, cands=cands)
        t3 = time.perf_counter()
        pack = build_context(kept, conn=s._con())
        t4 = time.perf_counter()
        rows.append(((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000,
                     (t4 - t3) * 1000, (t4 - t0) * 1000))

    avg = [sum(r[i] for r in rows) / len(rows) for i in range(5)]
    print(f"  查询编码（含改写）  {avg[0]:>8.0f} ms")
    print(f"  召回 + 融合          {avg[1]:>8.0f} ms")
    print(f"  重排（40 候选条级）  {avg[2]:>8.0f} ms   ← {avg[2] / avg[4] * 100:.0f}%")
    print(f"  拼上下文             {avg[3]:>8.0f} ms")
    print(f"  ─────────────────────────────")
    print(f"  合计                 {avg[4]:>8.0f} ms")
    print(f"\n  上下文 {len(pack.clauses)} 条 / {pack.n_chars} 字 / 约 {pack.est_tokens} token")


if __name__ == "__main__":
    main()
