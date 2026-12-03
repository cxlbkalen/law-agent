# -*- coding: utf-8 -*-
"""层间契约：编排层到底需要下游提供什么。

为什么要有这个文件
------------------
以前 `Deps` 里写的是具体类（`Retriever`、`AgentContextLayer`、`EntryLayer`）。
后果不是编译错误，而是**没人说得清边界在哪**：编排层随手调一个下游的私有方法，
测试就得造一整个真对象；想换实现（远程检索、假上下文）时，只能靠读源码猜。

Protocol 把"我需要什么"写成可执行的声明：
    · 编排层只需要 `search / merge / search_many`，不需要知道缓存怎么实现；
    · 只需要 `run(turn, remember, use_history)`，不需要知道摘要怎么滚；
    · 模型只要 `chat / complete / chat_json` 三招。
写在这里还有一个好处：`runtime_checkable` 让 `isinstance` 能用在测试里，
"这个假对象够不够格替身"不再靠人眼判断。

注意这是**结构性契约**，不是继承体系：任何对象只要长成这样就能塞进 `Deps`，
下游不需要 import 这个文件，也就不会产生反向依赖。
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMLike(Protocol):
    """模型客户端。三个方法分别对应：纯文本、要拿 usage/tool_calls、要 JSON。"""

    def chat(self, messages: list[dict], *, temperature: float | None = None,
             max_tokens: int | None = None, json_mode: bool | None = None) -> str: ...

    def complete(self, messages: list[dict], **kw) -> dict: ...

    def chat_json(self, messages: list[dict], **kw) -> Any: ...


@runtime_checkable
class RetrieverLike(Protocol):
    """检索门面。`need=False` 表示这个任务不需要法条（不是"没检到"）。"""

    def search(self, query: str, *, need: bool = True,
               top: int | None = None) -> Any: ...

    def search_many(self, queries: list[tuple[str, bool]],
                    *, parallel: bool = False) -> list: ...

    def merge(self, results: list, *, max_hits: int = 0) -> list: ...

    @property
    def concurrent(self) -> bool: ...


@runtime_checkable
class ContextLike(Protocol):
    """上下文层门面：一轮问答进、一段答复出。"""

    def run(self, turn, *, remember: bool = False, use_history: bool = False): ...


@runtime_checkable
class EntryLike(Protocol):
    """输入层门面：审核、去重、解析都在内部。"""

    def run(self, req): ...
