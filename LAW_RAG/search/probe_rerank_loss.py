# -*- coding: utf-8 -*-
"""诊断"召回有、重排丢"的三道题（30 题评测暴露）。

18 题时重排零损耗（15/15），扩到 30 题后掉到 22/25 —— 说明"重排不丢答案"是小样本假象。
这三题要分清是**阈值拦掉**还是**重排重新排序后掉出 Top5**，两者修法完全不同：
  阈值拦掉 → 分数整体偏低，是阈值与这批文本的标定问题
  排序掉出 → cross-encoder 有更偏好的候选，是模型判断问题
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from rerank import Reranker, rerank_search            # noqa: E402
from eval_chain import hit                            # noqa: E402

CASES = [
    ("老人去世没留遗嘱，房子怎么分", [{"law": "民法典", "arts": [1127]}]),
    ("自己写的遗嘱没经过公证，还有效吗", [{"law": "民法典", "arts": [1134]}]),
    ("借钱约定月息五分，受法律保护吗", [{"law": "民法典", "arts": [680]}]),
]


def main():
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    for q, truth in CASES:
        print("\n" + "=" * 92)
        print(q)
        print("=" * 92)
        f = Filters()
        _, pool, _, _ = s.search(q, top=40, filters=f)
        kept, info = rerank_search(s, rk, q, top=40, pool=40, filters=f, cands=pool)
        ranked = info["ranked"]
        pos = next((i for i, (sc, r) in enumerate(ranked, 1) if hit(r, truth)), 0)
        print(f"  池内真值名次（按整句重排分）：{pos or '未进池'}")
        print(f"  {'名次':<5}{'分数':>7}{'过阈':>5}  {'法规':<30}  真值")
        for i, (sc, r) in enumerate(ranked[:7], 1):
            star = "★" if hit(r, truth) else ""
            print(f"  {i:<5}{sc:>7.4f}{'是' if sc >= 0.55 else '否':>5}  "
                  f"{(r.get('title') or '')[:28]:<30}  {star}")
        if pos and pos > 7:
            sc, r = ranked[pos - 1]
            print(f"  ...\n  {pos:<5}{sc:>7.4f}{'是' if sc >= 0.55 else '否':>5}  "
                  f"{(r.get('title') or '')[:28]:<30}  ★")


if __name__ == "__main__":
    main()
