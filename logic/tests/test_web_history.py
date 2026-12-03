# -*- coding: utf-8 -*-
"""网页历史会话接口的测试（只读存档，不启服务）。

为什么要专门测：这两个接口会把**法律咨询原文**送回浏览器，它们的边界
（路径穿越、缺失 meta、旧格式 ts、超长会话）一旦出错，暴露的不是崩溃，
而是别人的对话。所以全部走纯函数测试，不依赖 HTTP。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")

import web_app as W                                                  # noqa: E402


def _write_session(root: Path, key: str, turns: list[dict], *, meta=True,
                   mtime: float | None = None) -> Path:
    d = root / key
    d.mkdir(parents=True, exist_ok=True)
    with (d / "turns.jsonl").open("w", encoding="utf-8") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    if meta:
        (d / "meta.json").write_text(json.dumps({
            "session_id": key, "created_at": "2026-11-19T10:00:00",
            "turns": len(turns), "updated_at": "2026-11-19T10:00:00",
        }, ensure_ascii=False), encoding="utf-8")
    if mtime is not None:
        os.utime(d / "turns.jsonl", (mtime, mtime))
    return d


def _turn(q: str, a: str = "答复正文", ts=1795001234.44) -> dict:
    return {"turn_id": "t_x", "session_id": "s", "index": 1, "ts": ts,
            "question": q, "answer": a, "rag_text": "", "messages": [],
            "tool_calls": [], "flags": ["a", "b"], "usage": {}}


class WebHistoryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="lca-hist-"))
        self._orig = W._memory_root
        W._memory_root = lambda: self.root          # 只改读取根目录，不碰真实存档

    def tearDown(self):
        W._memory_root = self._orig

    # ------------------------------------------------------------------ 清洗
    def test_clean_question_strips_input_header(self):
        self.assertEqual(
            W._clean_question("【用户输入】\n公司拖欠工资能仲裁吗？"),
            "公司拖欠工资能仲裁吗？")
        self.assertEqual(W._clean_question("【用户输入】\n【附件】\n合同原文"),
                         "合同原文")
        self.assertEqual(W._clean_question("  裸问题  "), "裸问题")
        self.assertEqual(W._clean_question(""), "")

    def test_iso_ts_accepts_float_and_iso(self):
        self.assertTrue(W._iso_ts(1795001234.44).startswith("2026-"))
        self.assertEqual(W._iso_ts("2026-11-19T10:00:00"), "2026-11-19T10:00:00")
        self.assertEqual(W._iso_ts(None), "")
        self.assertEqual(W._iso_ts("坏数据"), "坏数据")

    # ------------------------------------------------------------------ 列表
    def test_list_sessions_sorted_and_preview(self):
        now = time.time()
        _write_session(self.root, "web-old", [
            _turn("【用户输入】\n第一件事：欠薪")], mtime=now - 3600)
        _write_session(self.root, "web-new", [
            _turn("【用户输入】\n第二件事：押金")], mtime=now)
        got = W._list_sessions(10)
        self.assertEqual([s["key"] for s in got], ["web-new", "web-old"],
                         "最近写过的会话必须排在最上面")
        self.assertEqual(got[0]["preview"], "第二件事：押金")
        self.assertEqual(got[0]["turns"], 1)

    def test_list_sessions_survives_missing_meta(self):
        _write_session(self.root, "web-nometa", [_turn("问题")], meta=False)
        got = W._list_sessions(10)
        self.assertEqual(len(got), 1)
        self.assertTrue(got[0]["updated_at"], "meta 缺失时要用文件时间兜底")
        self.assertEqual(got[0]["turns"], 0)

    def test_list_sessions_ignores_non_sessions(self):
        (self.root / "empty-dir").mkdir()
        _write_session(self.root, "real", [_turn("问")])
        self.assertEqual([s["key"] for s in W._list_sessions(10)], ["real"])

    # ------------------------------------------------------------------ 历史
    def test_read_history_limits_and_normalizes(self):
        turns = [_turn(f"问题{i}", f"答{i}") for i in range(5)]
        _write_session(self.root, "web-1", turns)
        got = W._read_history("web-1", 2)
        self.assertEqual(got["total"], 5)
        self.assertEqual([t["question"] for t in got["turns"]], ["问题3", "问题4"],
                         "只回最近 N 轮，旧的由列表摘要承担")
        self.assertTrue(got["turns"][0]["ts"].startswith("2026-"))
        self.assertEqual(len(got["turns"][0]["flags"]), 2)

    def test_read_history_missing_session_is_empty(self):
        got = W._read_history("web-nope", 5)
        self.assertEqual(got["turns"], [])
        self.assertEqual(got["total"], 0)

    def test_session_key_blocks_path_traversal(self):
        """session 参数来自 URL，必须归一化到一层的目录名。"""
        self.assertNotIn("..", W._session_key("../../etc/passwd"))
        self.assertNotIn("/", W._session_key("../../etc/passwd"))
        self.assertNotIn("\\", W._session_key("..\\..\\windows"))
        # 归一化之后一定落在根目录下面一层
        got = W._read_history("../../etc/passwd", 3)
        self.assertEqual(got["turns"], [])

    def test_read_history_survives_broken_line(self):
        d = _write_session(self.root, "web-broken", [_turn("好问题")])
        with (d / "turns.jsonl").open("a", encoding="utf-8") as f:
            f.write("{这行不是 json\n")
        got = W._read_history("web-broken", 5)
        self.assertEqual(len(got["turns"]), 1, "坏行跳过，不能整份读失败")

    # ------------------------------------------------------------------ 删除
    def test_delete_removes_session_permanently(self):
        _write_session(self.root, "web-del", [_turn("要删的会话")])
        ok, where = W._delete_session("web-del")
        self.assertTrue(ok, where)
        self.assertFalse((self.root / "web-del").exists(), "目录必须被真的删掉")
        self.assertFalse(list(self.root.glob("_trash-*")), "不该留回收目录")
        self.assertEqual(W._list_sessions(10), [], "删掉的会话不该再出现在列表里")
        self.assertEqual(W._read_history("web-del", 5)["turns"], [],
                         "删掉的会话也不该还能读出历史")

    def test_delete_missing_session_reports_error(self):
        ok, why = W._delete_session("web-nothing")
        self.assertFalse(ok)
        self.assertIn("不存在", why)

    def test_delete_cannot_escape_memory_root(self):
        outside = Path(tempfile.mkdtemp(prefix="lca-outside-")) / "victim"
        outside.mkdir()
        ok, _ = W._delete_session("../" + outside.name)
        self.assertFalse(ok, "路径穿越必须被挡住")
        self.assertTrue(outside.exists(), "根目录外面的东西一个字节都不能动")

    def test_delete_never_removes_root_itself(self):
        ok, _ = W._delete_session("")
        self.assertFalse(ok)
        self.assertTrue(self.root.exists())

    def test_forget_cached_drops_in_memory_turns(self):
        """删了文件还要清内存：否则同一进程里模型仍"记得"这段对话。"""
        from agent_context.memory import MemoryStore
        import shutil as _sh

        store = MemoryStore(self.root)
        _write_session(self.root, "web-c", [_turn("会进缓存的一句话")])
        self.assertEqual(len(store.load_turns("web-c")), 1)   # 写进进程内缓存
        store.forget_cached("web-c")
        _sh.rmtree(self.root / "web-c")
        self.assertEqual(store.load_turns("web-c"), [],
                         "缓存没清的话，这里会捞回已删除的对话")


if __name__ == "__main__":
    unittest.main(verbosity=2)
