# -*- coding: utf-8 -*-
"""Top5 同质化：量化 + 离线试策略。

`probe_rerank_spread.py` 暴露的真相：复合问题缺的那半不是"召不回"，是**被挤掉了**。
  「离婚时房子怎么分，孩子归谁」→ 1084 排第 10 名，前面 8 条全是《婚姻家庭编解释(一)》
  「公司拖欠工资还把我辞退了」  → 85 排第 6 名，且第 3、4 名是同一条文的重复
Top5 被同一部解释/同一主题占满，这不是"缺子问题机制"，是**结果同质化**。

所以不用改召回、不用拆句子（那条路已证死：碎片丢了语境，召回率比整句还低）。
只要在"从排序结果里取 Top5"这一步加多样性约束。

一次重排很贵（17s/题），所以先 dump 分数，再离线试策略：
  P0 现状         分数序 + 阈值 + 位阶分档
  P1 + 同法配额    同一部法规最多 2 条（rerank_search 已有 max_per_doc，只是默认 0）
  P2 + 相邻条去重  同法且条号差 ≤2 的只留一条（同一段话被切成两片时会重复占位）
  P3 + 指导案例降位 指导性案例不是法条，不该和法条抢名额

指标两条腿：3 题复合的两半覆盖数，18 题评测的 Top5 不能掉。

用法:
  python probe_diversity.py            # 用缓存离线试策略
  python probe_diversity.py --dump     # 重建缓存（约 6 分钟）
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CACHE = os.path.normpath(os.path.join(HERE, "..", "_generated", "diversity_rank.json"))
THRESHOLD = 0.55

# 复合问题：(问题, [(方面名, [真值 dict])])
COMPOUND = [
    ("离婚时房子怎么分，孩子归谁",
     [("房子", [{"law": "民法典", "arts": [1087]}]),
      ("孩子", [{"law": "民法典", "arts": [1084]}])]),
    ("公司拖欠工资还把我辞退了，能要什么",
     [("工资", [{"law": "劳动合同法", "arts": [85]}]),
      ("辞退", [{"law": "劳动合同法", "arts": [87]}])]),
    ("买的房子漏水又有质量问题，能退吗",
     [("质量", [{"law": "民法典", "arts": [617, 582]}]),
      ("解除", [{"law": "民法典", "arts": [563, 610]}])]),
]


def dump():
    from hybrid_search import HybridSearcher, Filters
    from rerank import Reranker, rerank_search
    from eval_chain import hit

    evals = [json.loads(l) for l in open(os.path.join(HERE, "eval_set.jsonl"),
                                         encoding="utf-8") if l.strip()]
    s = HybridSearcher()
    rk = Reranker()
    rk.score("预热", [])

    out = {"eval": [], "compound": []}

    for item in evals:
        q, truth = item["q"], item["truth"]
        f = Filters()
        _, cands, _, _ = s.search(q, top=40, filters=f)
        if not cands:
            continue
        _, info = rerank_search(s, rk, q, top=40, pool=40, filters=f, cands=cands)
        out["eval"].append({
            "q": q,
            "rows": [pack_row(sc, r, [hit(r, truth)], []) for sc, r in info["ranked"]],
        })
        print("dump", q[:30], len(info["ranked"]))

    for q, halves in COMPOUND:
        f = Filters()
        _, cands, _, _ = s.search(q, top=40, filters=f)
        _, info = rerank_search(s, rk, q, top=40, pool=40, filters=f, cands=cands)
        out["compound"].append({
            "q": q,
            "halves": [h[0] for h in halves],
            "rows": [pack_row(sc, r, [hit(r, t) for _, t in halves],
                              [h[0] for h in halves])
                     for sc, r in info["ranked"]],
        })
        print("dump", q[:30], len(info["ranked"]))

    with open(CACHE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    print("已写入", CACHE)


def pack_row(score, row, hits, names):
    from artnum import cn2int
    seg = row.get("_best_seg")
    no = None
    if seg:
        # _best_seg = (条号标签"第一千零八十四条", 正文)，不是 (节点号, 正文)
        try:
            no = cn2int(str(seg[0]).strip("第条 "))
        except Exception:
            no = None
    if no is None:
        no = row.get("first_no")
    return {
        "score": round(float(score), 4),
        "law": row.get("title") or "",
        "cat": row.get("category") or "",
        "no": int(no) if isinstance(no, int) else None,
        "cid": row.get("chunk_id") or "",
        "hit": [bool(h) for h in hits],
        "bypass": bool(row.get("_article_hit")),
    }


# ---------------------------------------------------------------- 选择策略
def select(rows, top=5, threshold=THRESHOLD, per_law=0, adjacent=0,
           case_cap=None, dedup_exact=False):
    """case_cap: None 不限 / 0 不要指导案例 / n 最多 n 条。

    dedup_exact 只挡"同一部法的同一条"（重叠切片导致的重复占位），不挡相邻条——
    相邻条有时真的都要（第 46 条情形 + 第 47 条标准），挡了会伤单点问题。
    """
    kept, per = [], {}
    for r in rows:
        if not r["bypass"] and r["score"] < threshold:
            continue
        if case_cap is not None and r["cat"] == "指导性案例":
            if case_cap == 0:
                continue
            if sum(1 for k in kept if k["cat"] == "指导性案例") >= case_cap:
                continue
        if per_law and per.get(r["law"], 0) >= per_law:
            continue
        if dedup_exact and r["no"] and any(
                k["law"] == r["law"] and k["no"] == r["no"] for k in kept):
            continue
        if adjacent and r["no"]:
            dup = any(k["law"] == r["law"] and k["no"] and
                      abs(int(k["no"]) - int(r["no"])) <= adjacent for k in kept)
            if dup:
                continue
        kept.append(r)
        per[r["law"]] = per.get(r["law"], 0) + 1
        if len(kept) >= top:
            break
    return kept


POLICIES = [
    ("P0 现状",          dict()),
    ("P1 同法≤2",        dict(per_law=2)),
    ("P2 相邻条去重",     dict(adjacent=2)),
    ("P3 同法≤2+相邻",    dict(per_law=2, adjacent=2)),
    ("P4 P3+案例≤1",     dict(per_law=2, adjacent=2, case_cap=1)),
    ("P5 P3+案例不要",    dict(per_law=2, adjacent=2, case_cap=0)),
    ("P6 同条去重",       dict(dedup_exact=True)),
    ("P7 同法≤2+同条",    dict(per_law=2, dedup_exact=True)),
    ("P8 同法≤3+同条",    dict(per_law=3, dedup_exact=True)),
    ("P9 P7+案例≤1",     dict(per_law=2, dedup_exact=True, case_cap=1)),
]


def report():
    data = json.load(open(CACHE, encoding="utf-8"))
    ev, cp = data["eval"], data["compound"]

    print(f"{'策略':<18}{'18题 Top5':>12}{'复合两半覆盖':>14}   各题覆盖")
    print("-" * 104)
    for name, kw in POLICIES:
        hit_n = sum(1 for it in ev
                    if any(r["hit"][0] for r in select(it["rows"], **kw)))
        cov, detail = 0, []
        for it in cp:
            kept = select(it["rows"], **kw)
            got = [any(k["hit"][i] for k in kept) for i in range(len(it["halves"]))]
            cov += sum(got)
            detail.append("".join("有" if g else "缺" for g in got))
        print(f"  {name:<16}{hit_n:>8}/18{cov:>11}/6     {' '.join(detail)}")

    print("\n各策略在复合题上的 Top5 构成：")
    for name, kw in POLICIES[1:]:
        print(f"\n  【{name}】")
        for it in cp:
            kept = select(it["rows"], **kw)
            cells = []
            for k in kept:
                art = f"第{k['no']}条" if k["no"] else ""
                hit_names = [it["halves"][i] for i, h in enumerate(k["hit"]) if h]
                star = f"★{'/'.join(hit_names)}" if hit_names else ""
                cells.append(f"{k['law'][:12]}{art}[{k['score']:.2f}]{star}")
            print(f"    {it['q'][:22]:<24} " + " ｜ ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()
    if args.dump:
        dump()
    else:
        if not os.path.exists(CACHE):
            print("先跑 --dump 建缓存")
            return
        report()


if __name__ == "__main__":
    main()
