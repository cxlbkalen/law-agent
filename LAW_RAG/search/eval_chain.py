# -*- coding: utf-8 -*-
"""链路分段诊断：把"没答对"拆成召回漏、融合漏、重排漏三种。

原来的评测只认「法规名出现在标题」，看不出"召回到了《民法典》但召回的是第 1067 条，
不是第 1084 条"——这种情况按老口径算命中，实际上答案给错了。法律场景里条号错就是错。
所以这里用条号级真值（eval_set.jsonl），逐段量损耗：

  Dense@k   单路向量召回的正确答案数
  BM25@k    单路关键词召回的正确答案数
  RRF@k     融合后候选池里的正确答案数   ← 这是重排的天花板
  Final@5   最终输出的正确答案数

RRF@30 与 Final@5 的差 = 重排吃掉多少；Dense/BM25 与 RRF 的差 = 融合救回多少；
两者都低而 Final 也低 = 召回就是根因，重排再怎么调也白搭。

用法:
  python eval_chain.py                # 完整链路
  python eval_chain.py --pool 50      # 加深召回池看看天花板能到哪
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher, Filters   # noqa: E402
from rerank import Reranker, rerank_search, THRESHOLD          # noqa: E402
from artnum import articles as parse_articles      # noqa: E402


def hit(row, truth):
    """这一片是不是真值条文（法规名 + 条号）。

    两个口径修正（原版会把假答案算成命中）：
      1. 「刑法」不能命中《刑法修正案（九）》——修正案正文会引用被修改的条号，
         区间被撑开，于是一片讲恐怖活动犯罪的文字也能"覆盖"第 246 条。
      2. 优先核正文里是否真的有这条，而不是只看 first_no..last_no 区间；
         解析不出条号（罪名意见、修正案等）才退回区间。
    """
    title = row.get("title") or ""
    text = row.get("text") or ""
    for t in truth:
        law = t["law"]
        if law not in title:
            continue
        if "修正" in title and "修正" not in law:
            continue
        arts = t.get("arts") or []
        if not arts:
            return True                     # 真值只到法规级
        nos = {n for _, n, _ in parse_articles(text)}
        if nos:
            if any(a in nos for a in arts):
                return True
            continue
        fn, ln = row.get("first_no"), row.get("last_no")
        if fn is None or ln is None:
            continue
        if any(fn <= a <= ln for a in arts):
            return True
    return False


def first_rank(items, truth):
    for i, it in enumerate(items, 1):
        row = it[1] if isinstance(it, tuple) else it
        if hit(row, truth):
            return i
    return None


def rows_of(searcher, pairs):
    """召回结果给的是 (chunk_id, rank)，转成行记录才能校验条号。"""
    ids = [c for c, _ in pairs]
    if not ids:
        return []
    from hybrid_search import SQL_CHUNKS
    con = searcher._con()
    ph = ",".join("?" * len(ids))
    got = {r["chunk_id"]: dict(r) for r in con.execute(SQL_CHUNKS.format(ph=ph), ids)}
    con.close()
    return [got[c] for c in ids if c in got]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--pool", type=int, default=30, help="融合后送重排的候选数")
    ap.add_argument("--recall", type=int, default=30, help="单路召回深度")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default=None,
                    help="重排模型路径，缺省用 rerank.MODEL（large）；"
                         "换 base 做 A/B 时用这个参数")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--file", default=os.path.join(HERE, "eval_set.jsonl"))
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
    n = len(qs)
    s = HybridSearcher()
    rk_kwargs = {"device": args.device}
    if args.model:                      # 不传时才走 Reranker 的默认 MODEL
        rk_kwargs["model_path"] = args.model
    rk = None if args.no_rerank else Reranker(**rk_kwargs)
    if rk:
        rk.score("预热", [])

    cols = ["Dense", "BM25", "RRF", "Final", "Top1"]
    tally = {c: 0 for c in cols}
    rows = []
    lat_r, lat_k = [], []

    for item in qs:
        q, truth = item["q"], item["truth"]
        plan = s.rewriter.rewrite(q)
        f = Filters()
        if plan.regions:
            f.regions = list(plan.regions)

        # 单路召回：只看是否符合，不看名次（这里量的是"能不能进池"）
        t0 = time.perf_counter()
        dense = s.dense_recall(plan.normalized, f, k=args.recall)
        bm25 = s.bm25_recall(plan.topics, f, k=args.recall)
        _, pool, _, _ = s.search(q, top=args.pool, filters=f)
        t1 = time.perf_counter()
        rd = first_rank(rows_of(s, dense), truth)
        rb = first_rank(rows_of(s, bm25), truth)
        rr = first_rank(pool, truth)

        if rk:
            kept, _ = rerank_search(s, rk, q, top=args.k, pool=args.pool,
                                    threshold=args.threshold, filters=f, cands=pool)
            rf = first_rank(kept, truth)
            rf1 = 1 if (kept and hit(kept[0][1], truth)) else None
        else:
            rf = first_rank(pool[:args.k], truth)
            rf1 = 1 if (pool and hit(pool[0], truth)) else None
        t2 = time.perf_counter()
        lat_r.append((t1 - t0) * 1000)
        lat_k.append((t2 - t1) * 1000)

        for c, v in zip(cols, (rd, rb, rr, rf, rf1)):
            tally[c] += 1 if v else 0
        rows.append((q, plan.shape, rd, rb, rr, rf, rf1))

    print(f"条号级诊断｜{n} 题｜召回深度 {args.recall}｜融合池 {args.pool}｜"
          f"输出 Top{args.k}" + ("｜未重排" if args.no_rerank else "｜重排@%.2f" % args.threshold))
    print("=" * 84)
    print(f"{'问题':<32}{'形态':<11}{'Dense':>6}{'BM25':>6}{'RRF':>6}{'Final':>7}{'Top1':>6}")
    print("─" * 84)
    for q, shape, rd, rb, rr, rf, rf1 in rows:
        m = lambda x: "-" if x is None else str(x)   # noqa: E731
        tail = ""
        if rr and not rf:
            tail = "  ← 重排丢"
        elif rf and not rr:
            tail = "  ← ?"
        elif not rr:
            tail = "  ← 召回漏"
        print(f"{q[:30]:<32}{shape:<11}{m(rd):>6}{m(rb):>6}{m(rr):>6}{m(rf):>7}"
              f"{m(rf1):>6}{tail}")

    print("─" * 84)
    print(f"{'合计':<32}{'':<11}" + "".join(f"{tally[c]:>6}" for c in cols))
    print(f"{'命中率':<32}{'':<11}" + "".join(f"{tally[c] / n * 100:>5.0f}%" for c in cols))
    print(f"\n召回天花板 {tally['RRF']}/{n}，重排后 {tally['Final']}/{n}，"
          f"重排保留了 {tally['Final']}/{tally['RRF']} 的已召回答案")

    if lat_k and any(lat_k):
        def _pct(xs, p):
            xs = sorted(xs)
            return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
        print(f"延迟：召回+融合 均 {sum(lat_r) / len(lat_r):.0f}ms / "
              f"P50 {_pct(lat_r, .5):.0f}ms　重排 均 {sum(lat_k) / len(lat_k):.0f}ms / "
              f"P50 {_pct(lat_k, .5):.0f}ms　端到端 均 "
              f"{(sum(lat_r) + sum(lat_k)) / len(lat_r):.0f}ms")


if __name__ == "__main__":
    main()
