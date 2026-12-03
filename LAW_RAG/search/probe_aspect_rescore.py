# -*- coding: utf-8 -*-
"""用"缺的那半"给池内候选补打分——最后一个待验证的机制。

前四条路都不通，但它们的失败点各不相同，值得分清：
  拆句子召回   败在 **bi-encoder 需要语境**："孩子归谁" → 向量散了，1084 进不了池
  合并池重排   败在 **query 还是整句**，只覆盖一半的条文照样低分
  同法配额     败在**挤走的是司法解释一/二各 2 条**，配额压不住"同主题不同法"
  词频挑选     败在**信号太弱**（0.03 量级，法条不爱重复问题里的词）

但注意：**重排和召回是两种模型**。召回失败的碎片（"孩子归谁"），cross-encoder 未必要失败——
它把 query 和条文拼成一条序列看注意力，能判出"这个'谁'是不是在问抚养"。
所以最后一个假设 H4：**池内候选已经够了，只要用那一半的 query 重新打分，就能把它捞上来。**

测法：拿池内 40 条，用"那半"的原文当 query 逐条打分，看目标条排第几。
如果排第 1，机制成立：补充证据 = 池内 top-m（m≈6）重打分，成本约整句重排的 1/6。

用法:
  python probe_aspect_rescore.py
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters      # noqa: E402
from rerank import Reranker                            # noqa: E402
from eval_chain import hit                             # noqa: E402

# (整句, 已经覆盖的那半, 缺的那半, 期望捞回的条号)
CASES = [
    ("离婚时房子怎么分，孩子归谁", "离婚时房子怎么分", "孩子归谁", "民法典", 1084),
    ("公司拖欠工资还把我辞退了，能要什么", "公司拖欠工资", "把我辞退", "劳动合同法", 87),
    ("公司拖欠工资还把我辞退了，能要什么", "把我辞退", "公司拖欠工资", "劳动合同法", 85),
]


def main():
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    for q, covered, missing, want_law, want_no in CASES:
        print("\n" + "=" * 92)
        print(f"{q}")
        print(f"  用「{missing}」给池内候选重新打分，期望捞回 {want_law}第{want_no}条")
        print("=" * 92)

        _, pool, _, _ = s.search(q, top=40, filters=Filters())
        scores = rk.score(missing, pool, granularity="article")
        order = sorted(zip(scores, pool), key=lambda x: -x[0])

        print(f"  {'名次':<5}{'分数':>7}  {'法规':<30}{'条':>6}  真值")
        for i, (sc, r) in enumerate(order[:6], 1):
            seg = r.get("_best_seg")
            no = seg[0] if seg else ""
            mark = "★" if hit(r, [{"law": want_law, "arts": [want_no]}]) else ""
            print(f"  {i:<5}{sc:>7.4f}  {(r.get('title') or '')[:28]:<30}{str(no):>6}  {mark}")

        pos = next((i for i, (sc, r) in enumerate(order, 1)
                    if hit(r, [{"law": want_law, "arts": [want_no]}])), 0)
        if pos:
            print(f"  → 目标条在第 {pos} 名（{order[pos - 1][0]:.4f}）")
        else:
            print(f"  → 目标条不在池内，重打分也无从谈起")


if __name__ == "__main__":
    main()
