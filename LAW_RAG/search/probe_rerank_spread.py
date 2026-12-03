# -*- coding: utf-8 -*-
"""重排 Top5 的"集中度"：是不是五条都在讲同一件事。

`probe_aspect_recall2.py` 把"拆句子→分别召回"这条路走死了：碎片丢了语境，
改写后只剩"归属""抚养权"这种法条里根本不会出现的抽象词，召回率比整句还低。
（"孩子归谁"召不回 1084，"离婚后孩子由谁抚养"却能第 1 名——差别就在功能词。）

那就换一个假设 H3：**Top5 被同一主题的相邻条文占满**。
  离婚 → 5 条全是"财产分割"（1087 附近），没有一条讲"抚养"
  工资 → 5 条全是"劳动报酬"，没有一条讲"违法解除"
如果是这样，解法不是"再召回一遍"，而是**去冗余**：同法且条号相邻的只留一条，
腾出的位置自然给池内其他主题。这几乎是零成本。

要看的两个数：
  1. Top5 的条号分布（是否聚成一段）
  2. 缺的那半在池内排第几（决定去冗余能不能救它）

用法:
  python probe_rerank_spread.py
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from rerank import Reranker, rerank_search            # noqa: E402
from eval_chain import hit                            # noqa: E402
from artnum import articles as parse_articles         # noqa: E402
from probe_composite import COMPOUND                  # noqa: E402


def best_art(row):
    """这条候选里被重排选中的那一条的条号。"""
    seg = row.get("_best_seg")
    if seg:
        return seg[1]
    nos = [n for _, n, _ in parse_articles(row.get("text") or "")]
    return nos[0] if nos else None


def main():
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    for item in COMPOUND:
        q = item["q"]
        print("\n" + "=" * 96)
        print(q)
        print("=" * 96)
        f = Filters()
        _, cands, _, _ = s.search(q, top=40, filters=f)
        kept, info = rerank_search(s, rk, q, top=40, pool=40, filters=f, cands=cands)
        ranked = info["ranked"]                 # [(score, row)]
        print(f"  重排 {len(ranked)} 条，阈值内 {info['n_pass']} 条")
        print(f"  {'名次':<5}{'分数':>7}  {'法规':<26}{'条号':>7}  命中")
        for i, (sc, r) in enumerate(ranked[:12], 1):
            no = best_art(r)
            marks = []
            for half_q, truth in item["halves"]:
                if hit(r, truth):
                    marks.append("★" + half_q[:10])
            print(f"  {i:<5}{sc:>7.4f}  {(r.get('title') or '')[:24]:<26}{str(no):>7}  "
                  + " ".join(marks))

        # 缺的那半在池内第几名
        for half_q, truth in item["halves"]:
            pos = next((i for i, (sc, r) in enumerate(ranked, 1) if hit(r, truth)), 0)
            if pos:
                print(f"  → {half_q[:20]:<22} 池内第 {pos} 名"
                      f"（分数 {ranked[pos - 1][0]:.4f}）")
            else:
                print(f"  → {half_q[:20]:<22} 池内未出现")


if __name__ == "__main__":
    main()
