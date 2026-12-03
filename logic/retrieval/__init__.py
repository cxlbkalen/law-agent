# -*- coding: utf-8 -*-
"""检索层：把 LAW_RAG 的混合检索包成上游要的形状。

    from retrieval import Retriever
    res = Retriever().search("公司拖欠工资能仲裁吗")
    text = res.to_text()          # 可直接作为 agent_context 的 rag_text

层内结构：
    types.py      Hit / RetrievalResult / 渲染 / 跨任务合并
    engine.py     LAW_RAG 适配与降级（LawRAGEngine / NullEngine）
    retriever.py  门面：缓存、need 开关、合并、统计
    cli.py        python -m retrieval "问题"
"""

from .engine import LawRAGEngine, NullEngine
from .retriever import Retriever, build_retriever
from .types import Hit, RetrievalResult, merge_results, render_hits

__all__ = [
    "Retriever", "build_retriever",
    "LawRAGEngine", "NullEngine",
    "Hit", "RetrievalResult", "merge_results", "render_hits",
]
