# -*- coding: utf-8 -*-
"""结构化日志、失败可见性与落盘隐私的回归测试（离线）。

上次审计发现的三个断点，这里各锁一个：
    · Web 日志没有 trace_id —— 现在 ContextFilter / 显式 id 都要能落到一级字段；
    · 异常轮次被记成 ok —— 现在 index 与 load_trace 都必须显示 error；
    · sessions 原文裸奔 —— 现在落盘前脱敏，且能被 retention 清理。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core import log as L                        # noqa: E402
from lca_core import trace as T                      # noqa: E402
from lca_core.retention import apply, plan_sessions  # noqa: E402
from user_input.dedup import SessionStore, TurnRecord  # noqa: E402


@contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def read_lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


class TestStructuredLog(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._env = env(LCA_LOG_DIR=str(self.tmp), LCA_LOG_CONSOLE="0")
        self._env.__enter__()
        L.reset()

    def tearDown(self):
        L.reset()
        self._env.__exit__(None, None, None)

    def test_json_fields_and_redaction(self):
        LOG = L.get_logger("test")
        L.event(LOG, L.INFO, "probe.start", "来电 13812345678",
                email="someone@example.com", count=2)
        rows = read_lines(self.tmp / "lca.log")
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["level"], "INFO")
        self.assertEqual(r["event"], "probe.start")
        self.assertEqual(r["logger"], "lca.test")
        self.assertIn("T", r["ts"])
        self.assertIn("138****5678", r["message"])
        self.assertNotIn("13812345678", r["message"])
        self.assertNotIn("someone@example.com", json.dumps(r, ensure_ascii=False))
        self.assertEqual(r["attrs"]["count"], 2)

    def test_context_ids_are_promoted(self):
        LOG = L.get_logger("test")
        with T.turn(session_id="u1", turn_id="t1", save=False) as tr:
            L.event(LOG, L.INFO, "turn.start", "开始")
        r = read_lines(self.tmp / "lca.log")[0]
        self.assertEqual(r["trace_id"], tr.trace_id)
        self.assertEqual(r["session_id"], "u1")
        self.assertEqual(r["turn_id"], "t1")

    def test_explicit_ids_win_over_context(self):
        LOG = L.get_logger("test")
        L.event(LOG, L.ERROR, "turn.error", "失败", trace_id="tr_manual")
        r = read_lines(self.tmp / "lca.log")[0]
        self.assertEqual(r["trace_id"], "tr_manual")
        self.assertNotIn("attrs", r)

    def test_unwritable_dir_does_not_break_caller(self):
        blocker = self.tmp / "not-a-dir"
        blocker.write_text("x", encoding="utf-8")
        with env(LCA_LOG_DIR=str(blocker), LCA_LOG_CONSOLE="0"):
            L.reset()
            LOG = L.get_logger("test")
            L.event(LOG, L.INFO, "still.alive", "业务照常")
        # 日志丢了也不该抛异常；上面任何异常都会让这个测试失败


class TestFailureVisibility(unittest.TestCase):
    def test_exception_turn_is_indexed_as_error(self):
        tmp = Path(tempfile.mkdtemp())
        with env(LCA_TRACE_DIR=str(tmp)):
            with self.assertRaises(RuntimeError):
                with T.turn(session_id="u1", turn_id="t1",
                            trace_id="tr_boom"):
                    raise RuntimeError("模拟失败")
            row = read_lines(tmp / "index.jsonl")[-1]
            self.assertEqual(row["status"], "error")

            # 重启后只能靠磁盘回查，注册表已经没有这条
            T._REGISTRY.clear()
            loaded = T.load_trace("tr_boom", tmp)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.status, "error")
            self.assertIn("模拟失败", loaded.error)
            self.assertEqual([e.name for e in loaded.events][-1], "finish")

    def test_load_trace_missing(self):
        self.assertIsNone(T.load_trace("tr_不存在", Path(tempfile.mkdtemp())))


class TestSessionPrivacy(unittest.TestCase):
    def test_sessions_store_redacts_before_append(self):
        root = Path(tempfile.mkdtemp())
        store = SessionStore(root)
        store.append("u1", TurnRecord(turn_id="t1", ts=1, fp="f", simhash=0,
                                      text="我的手机号 13812345678"))
        row = read_lines(store.path("u1"))[0]
        self.assertIn("138****5678", row["text"])
        self.assertNotIn("13812345678", row["text"])
        self.assertEqual(row["fp"], "f")


class TestSessionRetention(unittest.TestCase):
    def test_old_session_files_are_planned_and_deleted(self):
        root = Path(tempfile.mkdtemp())
        old = root / "old.jsonl"
        old.write_text("{}\n", encoding="utf-8")
        old_ts = time.time() - 200 * 86400
        os.utime(old, (old_ts, old_ts))
        fresh = root / "fresh.jsonl"
        fresh.write_text("{}\n", encoding="utf-8")

        p = plan_sessions(days=14, root=root)
        self.assertEqual([i.path for i in p.items], [old])
        self.assertEqual(p.kept, 1)
        done, freed, errors = apply(p)
        self.assertEqual((done, errors), (1, []))
        self.assertGreater(freed, 0)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
