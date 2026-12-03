# -*- coding: utf-8 -*-
"""公共内核：各环节共用的配置、模型客户端与全链路埋点。

这里只放**与业务无关**的东西：怎么读 .env、怎么调模型、trace 记到哪。
任何带法律业务含义的逻辑都不该放进来——它是给 user_input / retrieval /
agent_context / orchestration 各层共用才存在的。

    from lca_core import trace
    with trace.turn(session_id="u1") as tr:
        ...
        print(tr.summary())
"""

from . import trace
from .config import ModelConfig, Settings, build_settings, get_settings, load_env
from .llm import ChatClient, LLMError, parse_json_loose
from .trace import Span, Trace, event, span, use_trace

__version__ = "0.1.0"

__all__ = ["ModelConfig", "Settings", "build_settings", "get_settings", "load_env",
           "ChatClient", "LLMError", "parse_json_loose",
           "trace", "Trace", "Span", "span", "event", "use_trace", "__version__"]
