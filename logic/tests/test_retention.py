# -*- coding: utf-8 -*-
"""`.data/` 保留策略测试。

重点不是"能不能删"，而是**该留的必须留住**：今天的 trace、还在用的会话、
以及那些名字认不出来的目录（宁可留着报出来，也不能猜着删）。
"""
from __future__ import annotations

import json
import os
import sys
import time
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core.retention import (apply, plan, plan_memory,   # noqa: E402
                                plan_traces, prune_index)


def make_trace_day(root: Path, day: str, files: int = 2, size: int = 100) -> Path:
    d = root / day
    d.mkdir(parents=True, exist_ok=True)
    for i in range(files):
        (d / f"tr_{i}.jsonl").write_text("x" * size, encoding="utf-8")
    return d


class TraceRotationTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.root = Path(tempfile.mkdtemp())
        self.today = date.today().isoformat()

    def day(self, n: int) -> str:
        return (date.today() - timedelta(days=n)).isoformat()

    def test_old_days_are_planned(self):
        make_trace_day(self.root, self.day(30))
        make_trace_day(self.root, self.day(20))
        make_trace_day(self.root, self.day(1))
        p = plan_traces(days=14, root=self.root)
        names = sorted(i.path.name for i in p.items)
        self.assertEqual(names, sorted([self.day(30), self.day(20)]))
        self.assertEqual(p.kept, 1)

    def test_today_is_never_deleted(self):
        make_trace_day(self.root, self.today)
        p = plan_traces(days=0, root=self.root)
        self.assertEqual(p.items, [], "正在写的目录删了没意义")
        self.assertEqual(p.kept, 1)

    def test_unknown_dir_is_skipped_not_deleted(self):
        (self.root / "scratch").mkdir()
        make_trace_day(self.root, self.day(30))
        p = plan_traces(days=14, root=self.root)
        self.assertEqual([i.path.name for i in p.items], [self.day(30)])
        self.assertTrue(any("scratch" in s for s in p.skipped), "认不出来要报出来")

    def test_size_limit_removes_oldest_first(self):
        # 三个各约 600KB 的目录，上限 1MB → 从最旧的开始删，删到线下为止
        for n in (40, 30, 20):
            make_trace_day(self.root, self.day(n), files=1, size=600_000)
        p = plan_traces(days=999, root=self.root, max_mb=1)
        self.assertEqual(len(p.items), 2, "删到总量 ≤ 上限即可，不多删")
        self.assertEqual(p.items[0].path.name, self.day(40), "按最旧优先")

    def test_missing_root_is_empty_plan(self):
        p = plan_traces(days=14, root=self.root / "nope")
        self.assertEqual(p.items, [])
        self.assertIn("没有需要清理", p.brief())


class MemoryRotationTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.root = Path(tempfile.mkdtemp())

    def session(self, name: str, days_old: int, turns: int = 2) -> Path:
        d = self.root / name
        d.mkdir(parents=True)
        ts = (datetime.now() - timedelta(days=days_old)).strftime("%Y-%m-%dT%H:%M:%S")
        (d / "meta.json").write_text(json.dumps({"session_id": name, "updated_at": ts}),
                                     encoding="utf-8")
        (d / "turns.jsonl").write_text(
            "\n".join(json.dumps({"index": i}) for i in range(turns)) + "\n",
            encoding="utf-8")
        return d

    def test_cold_session_is_planned(self):
        self.session("old", 120)
        self.session("warm", 10)
        p = plan_memory(days=90, root=self.root)
        self.assertEqual([i.path.name for i in p.items], ["old"])
        self.assertEqual(p.kept, 1)

    def test_session_without_meta_falls_back_to_mtime(self):
        d = self.root / "nometa"
        d.mkdir()
        f = d / "turns.jsonl"
        f.write_text("{}", encoding="utf-8")
        old = time.time() - 200 * 86400
        os.utime(f, (old, old))
        p = plan_memory(days=90, root=self.root)
        self.assertEqual([i.path.name for i in p.items], ["nometa"])

    def test_active_session_survives_zero_limit(self):
        self.session("now", 0)
        p = plan_memory(days=0, root=self.root)
        # days=0 表示"今天之前都算过期"，今天的会话仍在保留期内
        self.assertEqual([i.path.name for i in p.items], [])


class ApplyTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.root = Path(tempfile.mkdtemp())
        self.today = date.today().isoformat()
        self.old = (date.today() - timedelta(days=30)).isoformat()
        make_trace_day(self.root, self.old)
        make_trace_day(self.root, self.today)
        (self.root / "index.jsonl").write_text(
            json.dumps({"trace_id": "a", "started": f"{self.old}T10:00:00"}) + "\n" +
            json.dumps({"trace_id": "b", "started": f"{self.today}T10:00:00"}) + "\n",
            encoding="utf-8")

    def test_apply_deletes_and_frees(self):
        p = plan_traces(days=14, root=self.root)
        called: list[str] = []
        done, freed, errors = apply(p, on_trace_dir=lambda path: called.append(path.name))
        self.assertEqual(done, 1)
        self.assertGreater(freed, 0)
        self.assertEqual(errors, [])
        self.assertFalse((self.root / self.old).exists())
        self.assertTrue((self.root / self.today).exists())
        self.assertEqual(called, [self.old])

    def test_index_line_removed_with_day(self):
        p = plan_traces(days=14, root=self.root)
        apply(p, on_trace_dir=lambda path: prune_index(self.root, [path.name]))
        left = (self.root / "index.jsonl").read_text(encoding="utf-8")
        self.assertNotIn('"a"', left)
        self.assertIn('"b"', left)

    def test_apply_is_idempotent(self):
        p = plan_traces(days=14, root=self.root)
        apply(p)
        self.assertEqual(plan_traces(days=14, root=self.root).items, [])

    def test_dry_run_touches_nothing(self):
        """plan 是纯读的：出清单不能顺手把文件删了。"""
        before = sorted(x.name for x in self.root.iterdir())
        plan_traces(days=14, root=self.root)
        self.assertEqual(sorted(x.name for x in self.root.iterdir()), before)


class CombinedPlanTest(unittest.TestCase):
    def test_plan_merges_both_and_sorts(self):
        import tempfile
        tr = Path(tempfile.mkdtemp())
        mem = Path(tempfile.mkdtemp())
        make_trace_day(tr, (date.today() - timedelta(days=30)).isoformat())
        d = mem / "s1"
        d.mkdir()
        (d / "meta.json").write_text(json.dumps(
            {"updated_at": (datetime.now() - timedelta(days=200)).strftime(
                "%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
        p = plan(trace_days=14, memory_days=90, trace_root=tr, memory_root=mem)
        self.assertEqual(len(p.items), 2)
        self.assertEqual([i.path for i in p.items], sorted(i.path for i in p.items))
        self.assertIn("待清理 2 项", p.brief())


if __name__ == "__main__":
    unittest.main(verbosity=2)
