# -*- coding: utf-8 -*-
"""层间契约测试：编排层只有这些要求，其余一概不管。

两个目的：
1. 真实现满足契约（改了下游签名而忘了编排层，这里会先红）；
2. **假对象也满足契约**——这才说明契约是结构性而非继承式的，
   测试可以只造三项方法就把整条编排链跑起来。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-proto-"))

from agent_context import AgentContextLayer                            # noqa: E402
from lca_core.config import build_settings                             # noqa: E402
from orchestration.nodes import Deps, build_deps                       # noqa: E402
from orchestration.protocols import (ContextLike, EntryLike,           # noqa: E402
                                     LLMLike, RetrieverLike)
from orchestration.tests.test_orchestration import FakeEntry, FakeLLM  # noqa: E402
from retrieval import Retriever, build_retriever                       # noqa: E402


class FakeRetriever:
    """只实现契约里那几个方法的最小替身。"""

    concurrent = False

    def search(self, query, *, need=True, top=None):
        from retrieval import RetrievalResult
        return RetrievalResult(query=query, skipped=not need)

    def search_many(self, queries, *, parallel=False):
        return [self.search(q, need=n) for q, n in queries]

    def merge(self, results, *, max_hits=0):
        return []


class ProtocolTest(unittest.TestCase):
    def test_real_implementations_satisfy_contracts(self):
        self.assertIsInstance(FakeLLM(), LLMLike)
        self.assertIsInstance(Retriever(), RetrieverLike)
        self.assertIsInstance(FakeEntry(), EntryLike)
        self.assertIsInstance(AgentContextLayer(settings=build_settings()), ContextLike)

    def test_hand_written_stub_satisfies_retriever_contract(self):
        """能塞进 Deps 就够格，不需要继承任何类。"""
        self.assertIsInstance(FakeRetriever(), RetrieverLike)

    def test_missing_method_is_caught(self):
        class Half:
            def search(self, query, *, need=True, top=None):
                return None

        self.assertNotIsInstance(Half(), RetrieverLike)

    def test_deps_accepts_stub(self):
        d = Deps(settings=build_settings(), client=FakeLLM(), entry=FakeEntry(),
                 retriever=FakeRetriever())
        self.assertIsInstance(d.retriever, RetrieverLike)

    def test_build_deps_wires_real_objects(self):
        s = build_settings()
        d = build_deps(settings=s, client=FakeLLM(), entry=FakeEntry(),
                       retriever=Retriever()).ensure()
        self.assertIsInstance(d.retriever, RetrieverLike)
        self.assertIsInstance(d.context, ContextLike)
        self.assertIsNotNone(d.planner)
        self.assertIsNotNone(d.prompts)

    def test_default_retriever_is_conservative(self):
        """本地引擎不声明并发：预取会自动串行，不会白开线程池。"""
        self.assertFalse(build_retriever().concurrent)


if __name__ == "__main__":
    unittest.main(verbosity=2)
