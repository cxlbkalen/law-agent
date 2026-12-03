# -*- coding: utf-8 -*-
"""地域判断的端到端验证：判断在检索前完成，且三种结论各自正确落到上下文里。

重点不是"能不能问"，而是问了之后**材料还是给了**——硬中断会让用户拿不到
任何国家层面的原则性规定，那比不追问更糟。
"""
import sys, time
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from context import context_for
from hybrid_search import HybridSearcher
from rerank import Reranker

QS = [
    ("我骑电动车没带头盔扣多少钱", "required"),
    ("老房子加装电梯一楼不同意怎么办", "required"),
    ("工伤十级伤残能赔多少钱", "required"),
    ("员工在上班途中被车撞了算不算工伤", "none"),
    ("公司违反合同法不履行合同要承担什么责任", "none"),
    ("小区电梯广告的收益归谁", "none"),
    ("杭州小区电梯广告的收益归谁", "none"),      # 已给地区：判定仍是 none，不追问
    ("如何申请美国旅游签证", "none"),            # 域外，走另一条拒答逻辑
]

s = HybridSearcher(); rk = Reranker(); rk.score("预热", [])
bad = 0
for q, want in QS:
    t0 = time.perf_counter()
    p = context_for(q, searcher=s, reranker=rk, top=5, pool=40)
    dt = time.perf_counter() - t0
    a = p.region_ask
    ok = a.need == want
    bad += 0 if ok else 1
    print(f"{'✓' if ok else '✗'} {a.need:<9}{q}")
    print(f"   来源{a.source}  追问={'是' if a.ask else '否'}  "
          f"上下文{p.n_chars}字  {len(p.clauses)}条  {dt:.1f}s"
          f"  若追问: {(a.question[:34] + '…') if a.question else '—'}")
    head = p.text.split("\n")[1] if p.text.startswith("〔效力提示〕") else p.text[:40]
    print(f"   首页: {head[:70]}")
    if p.clauses:
        print(f"   首条: {p.clauses[0].header()[:56]}")
    print()
print(f"结论 {len(QS)-bad}/{len(QS)}")
