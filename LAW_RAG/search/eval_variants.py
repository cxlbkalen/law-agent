# -*- coding: utf-8 -*-
"""对照实验：检索指令前缀 / 同法规同条去重，对 Top-1、Top-5 的影响。"""
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import sqlite3

import chromadb
import torch
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.normpath(os.path.join(HERE, "..", "LAW_database"))
PREFIX = "为这个句子生成表示以用于检索相关文章："
SQL = """
SELECT c.chunk_id, c.first_article, c.text, d.title, d.category, d.validity
FROM chunks c JOIN documents d USING (doc_id) WHERE c.chunk_id IN ({ph})
"""


def load():
    torch.set_num_threads(8)
    m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    c = chromadb.PersistentClient(path=DB, settings=Settings(anonymized_telemetry=False))
    col = c.get_collection("law")
    con = sqlite3.connect(os.path.join(DB, "law.db"))
    con.row_factory = sqlite3.Row
    return m, col, con


def retrieve(m, col, con, q, prefix, top=10, pool=60):
    text = (PREFIX if prefix else "") + q
    v = m.encode([text], normalize_embeddings=True)[0].tolist()
    res = col.query(query_embeddings=[v], n_results=min(pool, col.count()),
                    include=["distances"])
    ids, dists = res["ids"][0], res["distances"][0]
    ph = ",".join("?" * len(ids))
    rows = {r["chunk_id"]: dict(r) for r in con.execute(SQL.format(ph=ph), ids)}
    out = []
    for cid, d in zip(ids, dists):
        r = rows.get(cid)
        if r:
            out.append((1 - d, r))
    return out


def dedup(hits, top):
    """同一部法规的同一个条号只保留最高分那条。"""
    seen, out = set(), []
    for score, r in hits:
        key = (r["title"], r["first_article"])
        if key in seen:
            continue
        seen.add(key)
        out.append((score, r))
        if len(out) >= top:
            break
    return out


def evaluate(qs, m, col, con, prefix, use_dedup, k=5):
    ok1 = okk = 0
    for q in qs:
        hits = retrieve(m, col, con, q["q"], prefix)
        if use_dedup:
            hits = dedup(hits, k)
        else:
            hits = hits[:k]
        rank = next((i for i, (s, r) in enumerate(hits, 1)
                     if any(e in r["title"] or e in r["text"] for e in q["expect"])), None)
        ok1 += 1 if rank == 1 else 0
        okk += 1 if rank else 0
    n = len(qs)
    return ok1 / n * 100, okk / n * 100


def main():
    qs = [json.loads(l) for l in
          open(os.path.join(os.path.dirname(__file__), "eval_questions.jsonl"),
               encoding="utf-8") if l.strip()]
    m, col, con = load()
    print(f"题库 {len(qs)} 条，向量库 {col.count():,} 条\n")
    print(f"{'配置':<28}{'Top-1':>8}{'Top-5':>8}")
    for prefix in (True, False):
        for dd in (False, True):
            a, b = evaluate(qs, m, col, con, prefix, dd)
            print(f"前缀={'有' if prefix else '无'} 去重={'有' if dd else '无':<12}"
                  f"{a:>7.0f}%{b:>7.0f}%")


if __name__ == "__main__":
    main()
