# -*- coding: utf-8 -*-
"""检索：Chroma 取向量近邻 -> SQLite 取正文与元数据。

用法:
  python search.py "劳动合同到期不续签需要赔偿吗"
  python search.py "交通事故责任" --top 8 --category 法律,行政法规
  python search.py --interactive
"""
import argparse
import json
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.normpath(os.path.join(HERE, "..", "LAW_database"))
SQLITE = os.path.join(DB_DIR, "law.db")
MODEL = "BAAI/bge-small-zh-v1.5"
COLLECTION = "law"
# BGE 中文模型的检索指令，只加在 query 上，document 端不加
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

SQL = """
SELECT c.chunk_id, c.chunk_index, c.char_start, c.char_end, c.n_chars,
       c.first_article, c.first_no, c.last_article, c.last_no, c.n_articles, c.text,
       d.doc_id, d.title, d.category, d.region, d.publish_date, d.validity
FROM chunks c JOIN documents d USING (doc_id)
WHERE c.chunk_id IN ({ph})
"""


def get_collection(db=DB_DIR):
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=db,
                                       settings=Settings(anonymized_telemetry=False))
    return client.get_collection(COLLECTION)


def fetch_chunks(ids, db=SQLITE):
    """从 SQLite 取切片正文与元数据，返回 {chunk_id: row dict}。"""
    if not ids:
        return {}
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    ph = ",".join("?" * len(ids))
    rows = con.execute(SQL.format(ph=ph), list(ids)).fetchall()
    con.close()
    return {r["chunk_id"]: dict(r) for r in rows}


VALID_STATUS = ("有效", "")
STATUS_PENALTY = {"已废止": 0.08, "被新版取代": 0.04, "已修改": 0.03,
                  "尚未生效": 0.06}
# 位阶先验：国家级法规在语料里只占 8%，不加以区分会被 92% 的地方法规淹没
CATEGORY_PRIOR = {"宪法": 0.03, "法律": 0.03, "行政法规": 0.02,
                  "司法解释": 0.015, "监察法规": 0.015, "指导性案例": 0.0,
                  "地方法规": 0.0}


def search(query, top=6, categories=(), exclude_invalid=False, region="",
           db=DB_DIR, sqlite_path=SQLITE, model_path=MODEL, dedup=True,
           status_mode="penalty", prior=True):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    torch.set_num_threads(4)
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_path, device="cpu")
    qv = m.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0].tolist()

    col = get_collection(db)
    n = col.count()
    if not n:
        return []
    # 元数据不在 Chroma 里，过滤靠 SQLite，所以先多取候选再筛
    filtered = bool(categories or exclude_invalid or region)
    n_fetch = min(n, max(top * 12, 60) if (filtered or dedup) else top)
    res = col.query(query_embeddings=[qv], n_results=n_fetch, include=["distances"])
    ids = res["ids"][0]
    dists = res["distances"][0]

    rows = fetch_chunks(ids, sqlite_path)
    cands = []
    for cid, dist in zip(ids, dists):
        r = rows.get(cid)
        if not r:
            continue
        if categories and r["category"] not in categories:
            continue
        if exclude_invalid and r["validity"] not in ("有效", ""):
            continue
        if region and r["region"] != region:
            continue
        cands.append((1 - dist, r, cid))

    # 时效性处理：penalty=对失效版本打折（默认，温和）；priority=直接压到后面；off=不处理
    def adj(item):
        score, r, _ = item
        v = score - STATUS_PENALTY.get(r["validity"], 0)
        if prior:
            v += CATEGORY_PRIOR.get(r["category"], 0)
        return v

    if status_mode == "penalty":
        cands.sort(key=lambda x: -adj(x))
    elif status_mode == "priority":
        cands.sort(key=lambda x: (0 if x[1]["validity"] in VALID_STATUS else 1, -x[0]))
    else:
        cands.sort(key=lambda x: -x[0])

    out, seen = [], set()
    for score, r, cid in cands:
        # 同一部法规的同一个条号只留最高分那条（多版本法规会刷屏）
        if dedup:
            key = (r["title"], r["first_article"])
            if key in seen:
                continue
            seen.add(key)
        out.append({
            "score": round(score, 4),
            "chunk_id": cid,
            "doc_id": r["doc_id"],
            "title": r["title"],
            "category": r["category"],
            "region": r["region"],
            "publish_date": r["publish_date"],
            "validity": r["validity"],
            "article": r["first_article"] or "",
            "article_no": r["first_no"],
            "last_article": r["last_article"] or "",
            "char_start": r["char_start"],
            "text": r["text"],
        })
        if len(out) >= top:
            break
    return out


def show(query, hits):
    print(f"\n问：{query}")
    print("─" * 78)
    if not hits:
        print("无结果")
        return
    for i, h in enumerate(hits, 1):
        cite = f"《{h['title']}》{h['article']}"
        meta = h["category"] + (f"·{h['region']}" if h["region"] else "")
        meta += f"｜{h['publish_date'] or '日期不详'}"
        if h["validity"] and h["validity"] != "有效":
            meta += f"｜⚠{h['validity']}"
        print(f"{i}. [{h['score']:.4f}] {cite}")
        print(f"   {meta}｜{h['chunk_id']}")
        body = h["text"].replace("\n", " ")
        print(f"   {body[:220]}{'…' if len(body) > 220 else ''}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*", help="检索问题")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--category", default="", help="限定类别，逗号分隔")
    ap.add_argument("--region", default="", help="限定省级区划")
    ap.add_argument("--exclude-invalid", action="store_true", help="只保留有效法规")
    ap.add_argument("--no-dedup", action="store_true", help="关闭同法规同条去重")
    ap.add_argument("--no-prior", action="store_true",
                    help="关闭位阶先验（默认开启：国家级法规优先于地方法规）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    cats = tuple(x.strip() for x in args.category.split(",") if x.strip())
    kw = dict(top=args.top, categories=cats, exclude_invalid=args.exclude_invalid,
              region=args.region, dedup=not args.no_dedup, prior=not args.no_prior)

    if args.interactive:
        col = get_collection()
        print(f"法律知识库（Chroma {col.count():,} 条向量）—— 输入问题，空行退出")
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            show(q, search(q, **kw))
        return

    q = " ".join(args.query).strip()
    if not q:
        ap.error("请提供检索问题")
    hits = search(q, **kw)
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=2))
    else:
        show(q, hits)


if __name__ == "__main__":
    main()
