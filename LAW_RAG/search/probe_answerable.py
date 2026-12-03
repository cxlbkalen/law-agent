# -*- coding: utf-8 -*-
"""核查：被判为"语料无答案"的三个问题，库里到底有没有对应条文。

上一轮我把「股票开户」「律师执业证怎么考」「注册资本」归成"硬凑"，
但如果律师法第五条就写着执业条件，那它们其实**有答案**，是我的标签错了。
"""
import sqlite3
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_search import SQLITE

CASES = [
    ("律师执业证怎么考", ["律师法"], ["执业证书", "执业", "考核"]),
    ("公司注册需要多少注册资本", ["公司法"], ["注册资本"]),
    ("股票开户需要什么条件", ["证券法", "证券公司"], ["开户", "账户"]),
]

c = sqlite3.connect(f"file:{SQLITE}?mode=ro", uri=True)
c.row_factory = sqlite3.Row

for q, laws, keys in CASES:
    print("=" * 88)
    print(f"【{q}】")
    for law in laws:
        rows = c.execute("""
            SELECT c.chunk_id, d.title, c.first_article, c.first_no, c.text
            FROM chunks c JOIN documents d USING(doc_id)
            WHERE d.title LIKE ? AND d.validity = '有效'
            ORDER BY c.chunk_index LIMIT 400
        """, (f"%{law}%",)).fetchall()
        hits = [r for r in rows if any(k in r["text"] for k in keys)]
        print(f"  《{law}》有效切片 {len(rows)} 条，含 {keys} 的 {len(hits)} 条")
        for r in hits[:2]:
            # 找出关键句所在位置
            snippet = ""
            for k in keys:
                i = r["text"].find(k)
                if i >= 0:
                    snippet = r["text"][max(0, i - 40):i + 90].replace("\n", " ")
                    break
            print(f"    {r['chunk_id']} {r['first_article']}｜{snippet[:110]}")
    print()
