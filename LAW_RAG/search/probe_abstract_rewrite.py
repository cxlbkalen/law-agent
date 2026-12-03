# -*- coding: utf-8 -*-
"""验证"场景词 → 抽象法律概念"的改写到不到位，是不是召回漏的真正开关。

背景：5 道召回漏里，至少有 4 道是**同一个病**——
  问「电梯广告收益」 法条写「共有部分产生的收入」
  问「打赏主播」     法条写「限制民事行为能力人…经法定代理人追认」
  问「电暖器爆炸」   法条写「产品存在缺陷造成他人损害」
  问「两年不能去同行」法条写「竞业限制的范围、地域、期限」
用户描述的是**生活场景**，法条写的是**构成要件**。中间那步不是同义词替换
（"假货→假冒伪劣"那种词级映射），而是**法律定性**：把场景归入某个请求权基础。

实验：同一批题，只换查询文本，其他一律不动（同一套召回、同一个池、同一个阈值）。
  A 原句                     —— 现状
  B 抽象概念（短）            —— 只给法律概念名
  C 抽象概念 + 构成要件词     —— 概念 + 法条自己的措辞
如果 C 能把真值捞进池而 A 不能，那改写的方向就确定了：不是加同义词，是加"定性"。

用法:
  python probe_abstract_rewrite.py
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from probe_recall_miss import hit_strict, rank_in     # noqa: E402

K = 2000

# (原句, [(标签, 改写后的查询)], 真值)
CASES = [
    ("小区电梯广告的收益归谁",
     [("B 概念", "业主共有部分收益归属"),
      ("C 概念+要件", "利用业主的共有部分产生的收入 扣除合理成本 属于业主共有")],
     [{"law": "民法典", "arts": [282]}]),
    ("未成年人在网络上打赏主播，家长能要回来吗",
     [("B 概念", "限制民事行为能力人 民事法律行为效力"),
      ("C 概念+要件", "限制民事行为能力人实施的民事法律行为 经法定代理人同意或者追认后有效 返还")],
     [{"law": "民法典", "arts": [19, 145]}]),
    ("侮辱诽谤他人构成什么罪",
     [("B 概念", "侮辱罪 诽谤罪"),
      ("C 概念+要件", "公然侮辱他人 捏造事实诽谤他人 情节严重 告诉的才处理")],
     [{"law": "刑法", "arts": [246]}]),
    ("买的电暖器爆炸把人炸伤，找谁赔",
     [("B 概念", "产品责任 缺陷 生产者"),
      ("C 概念+要件", "产品存在缺陷造成他人损害 生产者承担侵权责任 赔偿")],
     [{"law": "民法典", "arts": [1202]}]),
    ("离职后公司要求两年内不能去同行，合法吗",
     [("B 概念", "竞业限制 期限"),
      ("C 概念+要件", "竞业限制的人员范围 范围地域期限 解除或者终止劳动合同后")],
     [{"law": "劳动合同法", "arts": [24]}]),
]


def probe(s, text, truth):
    plan = s.rewriter.rewrite(text)
    f = Filters()
    d = s.dense_recall(plan.normalized, f, k=K)
    b = s.bm25_recall(plan.topics, f, k=K)
    _, pool, _, _ = s.search(text, top=40, filters=f, auto_relax=False)
    return {
        "topics": plan.topics,
        "dense": rank_in(s, d, truth, K),
        "bm25": rank_in(s, b, truth, K),
        "pool40": any(hit_strict(r, truth) for r in pool),
        "bm25_n": len(b),
    }


def main():
    s = HybridSearcher()
    print(f"{'查询':<40}{'改写 topics':<34}{'向量':>7}{'BM25':>7}{'进池40':>7}")
    print("-" * 100)
    wins = {"A": 0, "B": 0, "C": 0}
    for q, variants, truth in CASES:
        rows = [("A 原句", q)] + list(variants)
        print(f"\n【{q}】 真值 {truth[0]['law']} 第{'/'.join(map(str, truth[0]['arts']))}条")
        for tag, text in rows:
            r = probe(s, text, truth)
            key = tag[0]
            wins[key] += 1 if r["pool40"] else 0
            d = r["dense"] or f">{K}"
            b = r["bm25"] or (f">{K}" if r["bm25_n"] else "空转")
            print(f"  {tag:<8}{text[:32]:<34}{str(r['topics'])[:32]:<34}"
                  f"{str(d):>7}{str(b):>7}{'✓' if r['pool40'] else '✗':>7}")

    print("\n" + "-" * 100)
    print(f"进融合池（40）的题数：  A 原句 {wins['A']}/{len(CASES)}   "
          f"B 纯概念 {wins['B']}/{len(CASES)}   C 概念+要件 {wins['C']}/{len(CASES)}")


if __name__ == "__main__":
    main()
