# -*- coding: utf-8 -*-
"""sidecar 标量倒排索引的离线单测：不加载 900MB 向量库、不联网。"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hybrid_search import Filters                 # noqa: E402
from meta_index import MetaIndex, normalize_region  # noqa: E402


DOCS = [
    ("d1", "中华人民共和国劳动法", "法律", "", "有效", "2018-12-29"),
    ("d2", "保定市文明行为促进条例", "地方法规", "河北地方法规", "有效", "2021-01-01"),
    ("d3", "河北省知识产权保护条例", "地方法规", "河北地方法规", "有效", "2020-05-01"),
    ("d4", "旧版劳动争议调解仲裁法", "法律", "", "失效", "2007-12-29"),
]


def make_db(root: Path) -> Path:
    db = root / "law.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, category TEXT NOT NULL,
            region TEXT, publish_date TEXT, validity TEXT
        );
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY, doc_id TEXT, chunk_index INTEGER,
            text TEXT, first_article TEXT, first_no INTEGER, last_article TEXT,
            last_no INTEGER
        );
    """)
    con.executemany(
        "INSERT INTO documents "
        "(doc_id,title,category,region,validity,publish_date) VALUES (?,?,?,?,?,?)",
        DOCS)
    chunks = [
        ("c1", "d1", 0), ("c2", "d1", 1),
        ("c3", "d2", 0),
        ("c4", "d3", 0),
        ("c5", "d4", 0),
    ]
    con.executemany(
        "INSERT INTO chunks (chunk_id,doc_id,chunk_index,text) VALUES (?,?,?,'x')",
        chunks)
    con.commit()
    con.close()
    return db


def make_vectors(root: Path, n: int) -> None:
    ids = [f"c{i}" for i in range(1, n + 1)]
    (root / "vecs.ids.json").write_text(json.dumps(ids), encoding="utf-8")
    np.save(root / "vecs.fp32.npy", np.eye(n, 8, dtype=np.float32))


class TestMetaIndex(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = make_db(self.root)
        make_vectors(self.root, 5)
        self.idx = MetaIndex(self.root, self.db, verbose=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_normalize_region(self):
        self.assertEqual(normalize_region("河北地方法规"), "河北")
        self.assertEqual(normalize_region("保定市"), "保定")
        self.assertEqual(normalize_region("广西壮族自治区"), "广西")
        self.assertEqual(normalize_region(""), "")

    def test_build_and_load(self):
        self.assertTrue(self.idx.build())
        self.assertTrue(self.idx._load())
        self.assertIn("河北", self.idx.maps["r"])
        self.assertIn("保定", self.idx.maps["r"])
        self.assertIn("全国", self.idx.maps["r"])

    def test_category_posting(self):
        self.assertTrue(self.idx.build())
        rows = self.idx.rows_for(Filters(validity="有效", categories=["法律"]))
        self.assertEqual(rows.tolist(), [0, 1])       # c1/c2
        rows = self.idx.rows_for(Filters(validity="有效", categories=["地方法规"]))
        self.assertEqual(rows.tolist(), [2, 3])       # c3/c4

    def test_region_token_from_title_and_field(self):
        self.assertTrue(self.idx.build())
        rows = self.idx.rows_for(Filters(validity="有效", regions=["保定"]))
        self.assertEqual(rows.tolist(), [2], "保定市条例应从标题 token 命中")
        rows = self.idx.rows_for(Filters(validity="有效", regions=["河北省"]))
        self.assertEqual(rows.tolist(), [2, 3], "省级字段应按规范化 token 命中")

    def test_validity_is_hard_constraint(self):
        self.assertTrue(self.idx.build())
        rows = self.idx.rows_for(Filters(validity="有效", categories=["法律"]))
        self.assertNotIn(4, rows.tolist(), "失效法条不能进池")
        rows = self.idx.rows_for(Filters(validity="", categories=["法律"]))
        self.assertIn(4, rows.tolist(), "allow_superseded 时 validity 必须真放开")

    def test_year_range(self):
        self.assertTrue(self.idx.build())
        rows = self.idx.rows_for(Filters(validity="有效", year_from=2021))
        self.assertEqual(rows.tolist(), [2])

    def test_fingerprint_invalidates(self):
        self.assertTrue(self.idx.build())
        self.assertTrue(self.idx._load())
        # 模拟 ids 顺序变化：指纹必须失效，不能拿旧行号配新向量
        ids = json.loads((self.root / "vecs.ids.json").read_text(encoding="utf-8"))
        ids[0], ids[1] = ids[1], ids[0]
        (self.root / "vecs.ids.json").write_text(json.dumps(ids), encoding="utf-8")
        self.assertFalse(self.idx._load())

    def test_empty_posting_is_not_none(self):
        self.assertTrue(self.idx.build())
        rows = self.idx.rows_for(Filters(validity="有效", regions=["不存在的地区"]))
        self.assertIsNotNone(rows, "地域条件未命中必须返回空数组，不能退回全库")
        self.assertEqual(len(rows), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
