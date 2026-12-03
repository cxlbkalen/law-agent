# -*- coding: utf-8 -*-
"""补充证据用什么表述去召回——这一轮定死实现方式。

上一轮结论：合并池重排（1/6）无效，拆开重排（3/6）有效，但子问题**纯召回**
的 top5 也能到 3/6 —— 说明补充证据不值得付重排的钱，+0.25s 的召回就够。

现在只剩一个问题：**拿去召回的文本该是哪种**。两种候选：
  V1 事实段本身          「把我辞退」
  V2 事实段 + 收尾诉求    「把我辞退能要什么」

V2 的理由：收尾诉求里往往藏着真正的法律问题（"能退吗"=解除权，"能要什么"=请求权），
丢掉就等于把问题本身丢了，只留案情。
V1 的理由：诉求是通用词，可能把两段拉回同一语义，反而稀释。

每个事实段带自己的条号级真值，逐段看纯召回名次。

用法:
  python probe_aspect_recall2.py
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from eval_chain import hit                            # noqa: E402
from artnum import articles as parse_articles         # noqa: E402
from compound import split                            # noqa: E402

KS = (1, 3, 5, 8)

# (场景, [(事实段, 真值, 收尾诉求)])
CASES = [
    ("离婚时房子怎么分，孩子归谁", [
        ("离婚时房子怎么分", [{"law": "民法典", "arts": [1087]}], ""),
        ("孩子归谁", [{"law": "民法典", "arts": [1084]}], ""),
    ]),
    ("公司拖欠工资还把我辞退了，能要什么", [
        ("公司拖欠工资", [{"law": "劳动合同法", "arts": [85]}], "能要什么"),
        ("把我辞退", [{"law": "劳动合同法", "arts": [87]}], "能要什么"),
    ]),
    ("买的房子漏水又有质量问题，能退吗", [
        ("买的房子漏水", [{"law": "民法典", "arts": [617, 582]}], "能退"),
        ("有质量问题", [{"law": "民法典", "arts": [617, 582]}], "能退"),
    ]),
    # 收尾诉求本身就是一个独立法律问题（解除权），单独测
    ("（应为独立诉求段）", [
        ("漏水质量问题能退吗", [{"law": "民法典", "arts": [563, 610]}], ""),
    ]),
]


def rank_of(rows, truth):
    for i, r in enumerate(rows, 1):
        if hit(r, truth):
            return i
    return 0


def art_of(row, truth):
    nos = [n for _, n, _ in parse_articles(row.get("text") or "")]
    for t in truth:
        if hit(row, [t]):
            for a in t.get("arts") or []:
                if a in nos:
                    return f"第{a}条"
    return ""


def marks(rk):
    return "  ".join(f"{'✓' if (rk and rk <= k) else '✗'}" for k in KS)


def main():
    s = HybridSearcher()
    rows = []
    for scene, facts in CASES:
        print(f"\n【{scene}】 split() = {split(scene)}")
        for fact, truth, ask in facts:
            v1 = s.search(fact, top=max(KS), filters=Filters())[1]
            r1 = rank_of(v1, truth)
            print(f"  V1 {fact:<20}{marks(r1):<14}"
                  f"{'第' + str(r1) + '名 ' + art_of(v1[r1 - 1], truth) if r1 else '未命中'}")
            if ask:
                t2 = fact + ask
                v2 = s.search(t2, top=max(KS), filters=Filters())[1]
                r2 = rank_of(v2, truth)
                print(f"  V2 {t2:<20}{marks(r2):<14}"
                      f"{'第' + str(r2) + '名 ' + art_of(v2[r2 - 1], truth) if r2 else '未命中'}")
                rows.append((fact, truth, r1, r2))

    print("\n" + "-" * 92)
    print(f"有收尾诉求、可对比的 {len(rows)} 个事实段：{'':<20}"
          + "".join(f"{f'@top{k}':>5}" for k in KS))
    for tag, idx in (("V1 事实段", 2), ("V2 事实段+诉求", 3)):
        line = []
        for k in KS:
            c = sum(1 for r in rows if r[idx] and r[idx] <= k)
            line.append(f"{c}/{len(rows)}")
        print(f"  {tag:<18}" + "".join(f"{v:>7}" for v in line))


if __name__ == "__main__":
    main()
