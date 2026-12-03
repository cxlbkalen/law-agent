# -*- coding: utf-8 -*-
"""域外/不可答问题的信号探测。

要先回答：**能不能用某个可计算的信号，把"语料答不了的问题"和"有答案的问题"分开。**

候选信号：
  S1 分数绝对值      —— 已经知道饱和（≥0.99 占 4.7%），大概率无效
  S2 分数落差        —— Top1 与池内中位数的差；有明显落差说明"有一条特别像"
  S3 关键实体覆盖率  —— 问题里的实体/数字有多少真的出现在入选法条里
                        （"美国"在《出境入境管理法》里出现 0 次，但分数照样 0.9）
  S4 领域词 df       —— 问题里的核心词在语料中的文档频率，判断语料覆盖不覆盖

同时测误伤：涉外但**能**用中国法回答的问题（外国人在华就业、中国公民出境）
不该被拒。误拒比漏拒更糟。
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jieba
import jieba.posseg as pseg
from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, rerank_search
from context import build_context

jieba.setLogLevel(60)

# 1) 明确域外：问的是外国法/域外行为
FOREIGN = [
    "如何申请美国旅游签证",
    "在日本离婚财产怎么分",
    "德国公司法对股东有哪些义务",
]

# 2) 主题邻域内、但语料里没有具体答案
GAP = [
    "股票开户需要什么条件",
    "律师执业证怎么考",
    "公司注册需要多少注册资本",
]

# 3) 涉外但中国法能答——这些**不能**拒
FOREIGN_OK = [
    "外国人在中国工作需要办什么手续",
    "中国公民出境需要带什么证件",
    "香港公司在深圳设立分公司要走什么程序",
]

# 4) 正常可答（对照）
NORMAL = [
    "离婚时不满两周岁的小孩归谁",
    "买到假冒伪劣商品可以要求几倍赔偿",
    "公司没签书面劳动合同，员工可以主张什么",
]


def analyse(s, rk, q):
    f = Filters()
    plan = s.rewriter.rewrite(q)
    _, cands, _, _ = s.search(q, top=40, filters=f)
    kept, info = rerank_search(s, rk, q, top=5, pool=40, filters=f, cands=cands)
    pack = build_context(kept, conn=s._con())
    sc = sorted([k[0] for k in kept], reverse=True)
    body = " ".join(c.text for c in pack.clauses)

    # 关键实体：名词、数字、地名，取前 6 个
    ents = []
    for w, flag in pseg.cut(q):
        w = w.strip()
        if len(w) < 2:
            continue
        if flag in ("n", "ns", "nz", "nr", "nt", "m", "q", "eng"):
            if w not in ents:
                ents.append(w)
    ents = ents[:6]
    covered = [e for e in ents if e in body]

    return {
        "q": q,
        "n_pass": info["n_pass"],
        "n_ctx": len(pack.clauses),
        "top1": sc[0] if sc else 0.0,
        "gap": (sc[0] - sc[-1]) if len(sc) >= 2 else 0.0,
        "ents": ents,
        "cov": f"{len(covered)}/{len(ents)}",
        "cov_rate": len(covered) / len(ents) if ents else 0.0,
        "miss": [e for e in ents if e not in body],
    }


def main():
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    groups = [("域外（应拒）", FOREIGN), ("语料无答案（应拒）", GAP),
              ("涉外但可答（不该拒）", FOREIGN_OK), ("正常可答（对照）", NORMAL)]

    for name, qs in groups:
        print("\n" + "=" * 96)
        print(name)
        print("=" * 96)
        print(f"  {'问题':<30}{'过阈':>5}{'入上':>5}{'Top1':>7}{'落差':>7}"
              f"{'覆盖':>7}  未覆盖的实体")
        for q in qs:
            r = analyse(s, rk, q)
            print(f"  {r['q'][:28]:<30}{r['n_pass']:>5}{r['n_ctx']:>5}"
                  f"{r['top1']:>7.3f}{r['gap']:>7.3f}{r['cov']:>7}  "
                  f"{'、'.join(r['miss'])[:34]}")


if __name__ == "__main__":
    main()
