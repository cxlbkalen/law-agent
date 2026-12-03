# -*- coding: utf-8 -*-
"""给"没被覆盖的那半"从池内挑一条代表——用词频与 idf，不跑模型。

前几轮把三条路走死了：
  ① 拆句子用碎片召回 → 碎片丢语境，比整句还差（"孩子归谁"召不回 1084）
  ② 合并两半的候选池再重排 → rerank 的 query 还是整句，仍把"只覆盖一半"的判低分
  ③ 同法/相邻条配额 → 挤走的是司法解释（解释一、二各自 2 条），配额压不住

但数据里有个关键事实：**缺的那半往往就在池子里**（1084 排第 10、85 排第 6），
只是分数低。所以不用再召回，只要从"已召回的 40 条"里**认出哪一条在讲那一半**。

怎么认：那一半的问题文本经过改写后有一套法言法语主题词（"孩子归谁"→子女/抚养权/归属），
拿这些词在池内各条正文里算 idf 加权词频，分最高的就是它。
词表已经在库里（`Rewriter`），idf 也在库里（`_df`），成本是纯字符串匹配，毫秒级。

这一步只回答一个问题：**词频挑选器能不能把 1084 / 85 挑出来**。
挑得出来，才值得接进链路。

用法:
  python probe_aspect_pick.py
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters      # noqa: E402

# (整句, 已知被覆盖的那半, 没被覆盖的那半, 期望挑中的条号)
CASES = [
    ("离婚时房子怎么分，孩子归谁", "离婚时房子怎么分", "孩子归谁",
     "民法典", 1084),
    ("公司拖欠工资还把我辞退了，能要什么", "公司拖欠工资", "把我辞退",
     "劳动合同法", 87),
    ("公司拖欠工资还把我辞退了，能要什么", "把我辞退", "公司拖欠工资",
     "劳动合同法", 85),
]

# 词尾这些虚一点的成分去掉才有匹配力（法条写"抚养"，不写"抚养权"）
SUFFIX = ("权", "义务", "责任", "行为", "规定", "制度", "关系")


def variants(term):
    out = {term}
    for suf in SUFFIX:
        if term.endswith(suf) and len(term) - len(suf) >= 2:
            out.add(term[:-len(suf)])
    return out


def terms_of(s, text):
    """该子问题的主题词（改写层产出），再加字符二元组兜底。"""
    plan = s.rewriter.rewrite(text)
    ts = set()
    for t in plan.topics:
        ts |= variants(t)
    return plan.topics, ts


def score(text, terms, idf):
    """idf 加权词频：命中一个少见词比命中十个常见词更有说服力。"""
    if not text:
        return 0.0
    tot = 0.0
    for t in terms:
        c = text.count(t)
        if c:
            tot += idf.get(t, 3.0) * (1.0 + (c - 1) * 0.2)
    return tot


def main():
    s = HybridSearcher()
    for q, covered, missing, want_law, want_no in CASES:
        print("\n" + "=" * 92)
        print(f"{q}")
        print(f"  已覆盖：{covered}   未覆盖：{missing}   期望挑中：{want_law}第{want_no}条")
        print("=" * 92)

        topics, terms = terms_of(s, missing)
        print(f"  未覆盖那半的改写主题词：{topics}")
        print(f"  用于匹配的词形：{sorted(terms)}")

        idf = {}
        for t in terms:
            try:
                idf[t] = s._df(t)
            except Exception:
                idf[t] = 3.0

        _, pool, _, _ = s.search(q, top=40, filters=Filters())
        rows = s.rows_by_ids([r.get("chunk_id") for r in pool]) or pool
        scored = sorted(((score(r.get("text"), terms, idf), r) for r in pool),
                        reverse=True, key=lambda x: x[0])
        print(f"  池内 {len(pool)} 条，按该半的词频排序前 6：")
        for sc, r in scored[:6]:
            print(f"    {sc:>7.2f}  {(r.get('title') or '')[:34]:<36}"
                  f"{r.get('category','')}")

        # 期望条号在池内哪一条里
        want = [r for r in pool
                if want_law in (r.get("title") or "")
                and r.get("first_no") is not None and r.get("last_no") is not None
                and r["first_no"] <= want_no <= r["last_no"]]
        if not want:
            print(f"  → {want_law}第{want_no}条 不在池内，词频挑选无从下手")
            continue
        rank = next((i for i, (sc, r) in enumerate(scored, 1)
                     if r.get("chunk_id") == want[0].get("chunk_id")), 0)
        print(f"  → 目标条在词频序里排第 {rank} 名")


if __name__ == "__main__":
    main()
