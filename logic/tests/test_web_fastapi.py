# -*- coding: utf-8 -*-
"""FastAPI Web 层路由冒烟测试：不启真实服务、不调模型。"""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LCA_OFFLINE", "1")

import web_app as W                                                  # noqa: E402
from fastapi.testclient import TestClient                            # noqa: E402


class _Stats:
    def to_dict(self):
        return {"rounds": 1, "rag_calls": 0}


class _Out:
    ok = True
    answer = "测试答复"
    session_id = "s-test"
    turn_id = "t-test"
    trace_id = "tr-test"
    blocked = False
    flags = ["unit"]
    errors = []
    unfinished = []
    plan = []
    stats = _Stats()
    trace = []


class _Agent:
    def run(self, text, *, session_id="", turn_id="", trace_id="", stream_sink=None):
        if stream_sink:
            stream_sink("测试")
        out = _Out()
        out.session_id = session_id or out.session_id
        out.turn_id = turn_id or out.turn_id
        out.trace_id = trace_id or out.trace_id
        return out


class _State:
    def __init__(self):
        self.ready = True
        self.mode = "demo"
        self.model = "fake"
        self.retrieval = {}
        self.init_error = ""
        self.started = time.perf_counter()
        self.chat_lock = threading.Lock()
        self.warmup_started = True          # 阻止 lifespan 真去预热
        self.agent = _Agent()

    def status(self):
        return {"ready": True, "mode": "demo", "model": "fake",
                "retrieval": {}, "init_error": "", "uptime_s": 0.1,
                "busy": False, "sse": True}


class FastApiWebTest(unittest.TestCase):
    def setUp(self):
        self._orig = W.STATE
        W.STATE = _State()
        self.client = TestClient(W.app)

    def tearDown(self):
        W.STATE = self._orig

    def test_index_and_status(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])
        self.assertEqual(self.client.get("/favicon.ico").status_code, 204)

        s = self.client.get("/api/status").json()
        self.assertTrue(s["sse"])
        self.assertTrue(s["ready"])

    def test_chat_happy_path(self):
        r = self.client.post("/api/chat", json={"text": "欠薪怎么办",
                                                "session_id": "s-test"})
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["answer"], "测试答复")
        self.assertTrue(d["trace_id"].startswith("tr_"))
        self.assertTrue(d["turn_id"].startswith("t_"))

    def test_chat_validation(self):
        self.assertEqual(self.client.post("/api/chat", json={}).status_code, 400)
        self.assertEqual(self.client.post(
            "/api/chat", json={"text": "x" * 20001}).status_code, 400)

    def test_sse_stream(self):
        r = self.client.get("/api/stream", params={"text": "欠薪", "session_id": "s"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("text/event-stream", r.headers["content-type"])
        self.assertIn("event: status", r.text)
        self.assertIn("event: delta", r.text)
        self.assertIn("event: done", r.text)
        self.assertIn("测试答复", r.text)

    def test_trace_and_history_guards(self):
        self.assertEqual(self.client.get("/api/trace").status_code, 400)
        self.assertEqual(self.client.get("/api/history").status_code, 400)
        self.assertEqual(self.client.get("/api/trace", params={"trace_id": "nope"}).status_code,
                         404)

    def test_new_session(self):
        d = self.client.post("/api/new").json()
        self.assertTrue(d["session_id"].startswith("web-"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
