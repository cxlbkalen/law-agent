# -*- coding: utf-8 -*-
"""召回漏逐题归因：池里没有，到底是哪一路没给、给到第几名。

30 题评测里 5 题"池内无真值"（RRF 列就是空的）。对每题要分清三件事：
  1. 真值条文在库里长什么样   —— 切片覆盖几条法条、是否被邻居条文稀释
  2. 向量这一路排第几         —— bi-encoder 的语义匹配失败，还是根本没编码好
  3. 关键词这一路排第几       —— BM25 缺什么词（问法用词与法条用词不重合）

"排第 900 名"和"排第 45 名"是完全不同的问题：
前者是语义/词面都没对上，只能靠改写或换模型；
后者说明**桥接词**差一点，加一路同义扩展就能救。

用法:
  python probe_recall_miss.py
  python probe_recall_miss.py --k 3000
"""
import argparse
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search import HybridSearcher, Filters     # noqa: E402
from eval_chain import hit                            # noqa: E402
from artnum import articles as parse_articles         # noqa: E402

# 30 题里 RRF 列为空的 5 题
MISS = [
    ("小区电梯广告的收益归谁", [{"law": "民法典", "arts": [282]}]),
    ("未成年人在网络上打赏主播，家长能要回来吗",
     [{"law": "民法典", "arts": [19, 145]}]),
    ("侮辱诽谤他人构成什么罪", [{"law": "刑法", "arts": [246]}]),
    ("买的电暖器爆炸把人炸伤，找谁赔",
     [{"law": "民法典", "arts": [1202]}]),
    ("离职后公司要求两年内不能去同行，合法吗",
     [{"law": "劳动合同法", "arts": [24]}]),
]


def rows_of(s, pairs, limit=None):
    ids = [c for c, _ in pairs][:limit]
    if not ids:
        return []
    return s.rows_by_ids(ids)


def hit_strict(row, truth):
    """和 eval_chain.hit 同逻辑，但法规名要精确匹配。

    评测用的 hit() 是 `law in title`，"民法典"会命中各编司法解释——
    诊断时要把这两种情况分开，否则会把"命中了司法解释"当成"命中了民法典"。
    """
    title = row.get("title") or ""
    nos = {n for _, n, _ in parse_articles(row.get("text") or "")}
    for t in truth:
        if not exact_title(title, t["law"]):
            continue
        arts = t.get("arts") or []
        if not arts:
            return True
        if arts and any(a in nos for a in arts):
            return True
        fn, ln = row.get("first_no"), row.get("last_no")
        if not nos and fn is not None and ln is not None and any(fn <= a <= ln for a in arts):
            return True
    return False


def rank_in(s, pairs, truth, cap):
    """真值在指定召回列表里的名次（1-based），超出 cap 记 0。"""
    rows = rows_of(s, pairs, limit=cap)
    for i, r in enumerate(rows, 1):
        if hit_strict(r, truth):
            return i
    return 0


def exact_title(title, law):
    """法规名精确匹配，不要子串。

    `title LIKE '%民法典%'` 会把《民法典》各编的**司法解释**一起捞进来
    （"最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（二）"），
    于是"民法典第 19 条"会匹配到解释（二）自己的第 19 条——这是上一版脚本的错误来源。
    """
    t = (title or "").replace("中华人民共和国", "")
    if law in ("婚姻家庭编的解释（一）", "民间借贷"):
        return law in t
    if "关于适用" in title or "解释" in t or "规定" in t and law not in t:
        return False
    return t.strip() == law


def carriers_of(s, law, arts):
    """覆盖真值条号、且**能真正解析出该条正文**的切片，正文最完整的排前面。"""
    con = s._con()
    out = []
    for a in arts:
        rr = con.execute("""
            SELECT c.chunk_id, c.n_chars, c.n_articles, c.first_no, c.last_no,
                   c.text, d.title
            FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.first_no IS NOT NULL AND c.first_no <= ? AND c.last_no >= ?
        """, (a, a)).fetchall()
        for cid, nch, nart, fn, ln, text, title in rr:
            if not exact_title(title, law):
                continue
            segs = parse_articles(text or "")
            pos = next((i for i, (_, n, _) in enumerate(segs) if n == a), -1)
            body = next((b for _, n, b in segs if n == a), "")
            out.append({"art": a, "cid": cid, "chars": nch, "n_art": nart,
                        "range": f"{fn}-{ln}", "n_seg": len(segs),
                        "seg_pos": pos, "body": body, "title": title})
    # 能解析出正条的优先，其次切片里法条数少（稀释轻）的优先
    out.sort(key=lambda c: (0 if c["seg_pos"] >= 0 else 1, c["n_art"] or 99))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2000, help="单路召回深度（看真实名次）")
    args = ap.parse_args()

    s = HybridSearcher()

    for q, truth in MISS:
        plan = s.rewriter.rewrite(q)
        f = Filters()
        law, arts = truth[0]["law"], truth[0]["arts"]
        print("\n" + "=" * 96)
        print(f"{q}")
        print(f"  真值 {law} 第{'/'.join(map(str, arts))}条")
        print(f"  改写 topics={plan.topics}  shape={plan.shape}")
        print("=" * 96)

        carriers = carriers_of(s, law, arts)
        print(f"\n  真值条文的正文载体（共 {len(carriers)} 个，按稀释程度排序）：")
        for c in carriers[:3]:
            where = ("切片首位" if c["seg_pos"] == 0 else
                     f"切片内第 {c['seg_pos'] + 1}/{c['n_seg']} 段" if c["seg_pos"] >= 0
                     else "该切片里没有正条（只是引用）")
            print(f"    {c['cid']}  {c['chars']}字夹{c['n_art']}条  {where}")
        body = carriers[0]["body"] if carriers and carriers[0]["body"] else "(无)"
        print(f"\n  真值条文原文：{body[:120].replace(chr(10), ' ')}")

        d_pairs = s.dense_recall(plan.normalized, f, k=args.k)
        b_pairs = s.bm25_recall(plan.topics, f, k=args.k)
        rd = rank_in(s, d_pairs, truth, args.k)
        rb = rank_in(s, b_pairs, truth, args.k)
        print(f"\n  向量（规范化原句）深度 {len(d_pairs)}：真值名次 "
              f"{rd if rd else f'>{args.k}'}")
        if not b_pairs:
            print(f"  关键词（topics）深度 0：**整路空转**，topics 里没有一个词在语料中出现")
        else:
            print(f"  关键词（topics）深度 {len(b_pairs)}：真值名次 "
                  f"{rb if rb else f'>{args.k}'}")

        top = rows_of(s, d_pairs, limit=3)
        print("\n  向量榜首三条（它们凭什么压过真值）：")
        for i, r in enumerate(top, 1):
            snip = (r.get("text") or "").replace("\n", " ")[:54]
            print(f"    {i}. {(r.get('title') or '')[:26]:<28}{snip}")


if __name__ == "__main__":
    main()
