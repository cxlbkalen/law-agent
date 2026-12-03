# -*- coding: utf-8 -*-
"""用户输入层：多格式接入 → 归一化 → 内容安全 → 去重 → EntryPacket。

    from user_input import EntryLayer, IngressRequest
    pkt = EntryLayer().run("公司拖欠工资三个月，能仲裁吗")

层内结构：
    types.py       数据契约（IngressRequest / EntryPacket / GuardResult / DedupResult）
    attachments.py 附件类型嗅探与文本抽取
    vision.py      图片/扫描件的多模态理解
    normalize.py   归一化与正文拼装
    dedup.py       去重与会话记忆
    guard/         内容安全（信号召回 + 模型判意图）
    nodes.py       LangGraph 节点
    graph.py       图装配 + EntryLayer 门面
"""

from .graph import EntryLayer, build_graph
from .nodes import Deps, build_deps
from .types import (Attachment, DedupResult, EntryPacket, GuardResult,
                    IngressRequest, VisionResult)

__all__ = [
    "EntryLayer", "build_graph", "Deps", "build_deps",
    "IngressRequest", "EntryPacket", "Attachment",
    "GuardResult", "DedupResult", "VisionResult",
]
