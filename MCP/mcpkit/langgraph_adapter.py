"""LangGraph / LangChain 适配层：把 MCP 工具变成 Agent 可直接挂载的工具。

用法（LangGraph ReAct）
    from langgraph.prebuilt import create_react_agent
    from mcpkit import MCPHub
    from mcpkit.langgraph_adapter import build_tools, tools_prompt

    hub = MCPHub.from_file("examples/wenshucha.json")
    tools = build_tools(hub)
    agent = create_react_agent(model, tools, prompt=tools_prompt(hub, tools))

用法（手搓 StateGraph + ToolNode）
    from langgraph.graph import StateGraph, MessagesState
    from langgraph.prebuilt import ToolNode
    graph.add_node("tools", ToolNode(tools))

设计取舍
  - 工具出错不抛异常，而是返回 {"error": ...} 的 JSON 文本：
    Agent 里一次工具失败不该让整张图崩掉，模型看到错误还能自己改参数重试
  - 默认把结果压成文本（省 context），需要结构化数据时用 result_mode="json"
  - 同时提供同步与异步入口，ToolNode 在 async 图里会自动走 coroutine
  - langchain_core 是可选依赖：没装时只有 build_tools 报错，mcpkit 内核照常可用
"""

import asyncio
import json
import re
import typing

from .errors import MCPConfigError, MCPError
from .tools import ToolSpec, describe_tools, load_tool_specs

try:  # 可选依赖
    from langchain_core.tools import StructuredTool

    LANGCHAIN_AVAILABLE = True
except Exception:  # pragma: no cover - 环境未装依赖时走这个分支
    StructuredTool = None
    LANGCHAIN_AVAILABLE = False


_INSTALL_HINT = (
    "缺少 LangChain 依赖。请先安装：\n"
    "    pip install langchain-core langgraph\n"
    "（mcpkit 内核不依赖它们，可先用 MCPHub.call_text 直接调工具）"
)

_PY_TYPES = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def require_langchain():
    if not LANGCHAIN_AVAILABLE:
        raise MCPConfigError(_INSTALL_HINT)


def _safe_identifier(name):
    """pydantic 字段名必须是合法 Python 标识符。"""
    cleaned = re.sub(r"\W", "_", name, flags=re.UNICODE)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "f_" + cleaned
    return cleaned


def _py_type(prop):
    """JSON Schema 片段 → Python 类型（含枚举转 Literal）。"""
    enum = prop.get("enum")
    if isinstance(enum, list) and enum and all(isinstance(x, str) for x in enum):
        try:
            return typing.Literal[tuple(enum)]  # type: ignore[valid-type]
        except Exception:
            return str
    t = prop.get("type")
    if t == "array":
        item = prop.get("items") or {}
        inner = _py_type(item) if isinstance(item, dict) else str
        return typing.List[inner]  # type: ignore[valid-type]
    return _PY_TYPES.get(t, str)


def build_args_model(spec):
    """按工具 schema 造一个 pydantic 模型，让 LangChain 能生成准确的参数描述。

    返回 (model, back_map)：back_map 把合法字段名映射回服务端原始参数名。
    """
    try:
        from pydantic import Field, create_model
    except ImportError:  # pragma: no cover
        return None, {}

    required = set(spec.required)
    fields = {}
    back_map = {}
    for raw_name, prop in spec.properties.items():
        field_name = _safe_identifier(raw_name)
        if field_name != raw_name:
            back_map[field_name] = raw_name
        desc = re.sub(r"\s+", " ", prop.get("description") or "").strip()[:400]
        py_type = _py_type(prop)
        if field_name in required or raw_name in required:
            fields[field_name] = (py_type, Field(..., description=desc))
        else:
            default = prop.get("default", None)
            fields[field_name] = (typing.Optional[py_type], Field(default, description=desc))
    if not fields:
        return None, {}
    name = re.sub(r"\W", "_", spec.llm_name()) or "Args"
    try:
        return create_model(name, **fields), back_map
    except Exception:
        return None, {}  # schema 太刁钻就退回自由 dict


class McpToolkit:
    """一个 MCP 服务（或一组服务）的工具集合，可反复取 tools()。"""

    def __init__(self, target, *, only=None, exclude=None, prefix_server=None,
                 name_prefix="", result_mode="text", max_result_chars=None, raise_on_error=False,
                 server_timeout=None, tag_server=True, drop_result_keys=("_coverage",)):
        """
        target          : MCPAtom / MCPHub / MCPClient / 配置路径 / 配置 dict
        only / exclude  : 工具名白名单 / 黑名单，支持 "server/tool"
        prefix_server   : 是否给工具名加服务前缀（默认多服务加、单服务不加）
        name_prefix     : 统一给函数名加命名空间，如 "law_" → law_search_judgments，
                          用来避开宿主工程里已有的同名工具
        result_mode     : "text" 返回压缩文本（省 context）｜ "json" 返回结构化 dict
        max_result_chars: 单次结果字符上限，默认取服务配置里的值
        raise_on_error  : True 时工具异常向上抛（默认转成错误 JSON 返回给模型）
        tag_server      : 给工具描述加上「数据来源」标签，模型更容易判断该用哪个
        drop_result_keys: 从结果里剔除的顶层字段（默认去掉文书查的 _coverage 元数据块，
                          每次调用都重复上千字符，纯占上下文；传 None 保留全部）
        """
        require_langchain()
        self.target = target
        self.only = only
        self.exclude = exclude
        self.prefix_server = prefix_server
        self.name_prefix = name_prefix or ""
        self.result_mode = result_mode
        self.max_result_chars = max_result_chars
        self.raise_on_error = raise_on_error
        self.server_timeout = server_timeout
        self.tag_server = tag_server
        self.drop_result_keys = drop_result_keys
        self._specs = None
        self._tools = None
        self._back_maps = {}
        self._routes = {}

    # -- 元信息 ------------------------------------------------------------
    def specs(self, refresh=False):
        if self._specs is None or refresh:
            self._specs = load_tool_specs(
                self.target, only=self.only, exclude=self.exclude,
                prefix_server=self.prefix_server, name_prefix=self.name_prefix,
            )
        return self._specs

    def clients(self):
        from .tools import _as_client_map
        return _as_client_map(self.target)

    def spec_for(self, llm_name):
        for s in self.specs():
            if s.llm_name() == llm_name:
                return s
        raise MCPConfigError("没有对应的工具：%s" % llm_name)

    def prompt(self, *, header=None, desc_limit=900):
        """可直接作为 system prompt 的工具清单。"""
        return describe_tools(self.specs(), header=header, desc_limit=desc_limit)

    # -- 调用 --------------------------------------------------------------
    def _invoke(self, llm_name, kwargs):
        spec = self.spec_for(llm_name)
        back = self._back_maps.get(llm_name) or {}
        args = {}
        for key, val in (kwargs or {}).items():
            if val is None:
                continue  # 可选参数没填就别发给服务端，省得触发校验错误
            args[back.get(key, key)] = val
        spec.check_arguments(args)
        clients = self.clients()
        client = clients.get(spec.server) or next(iter(clients.values()))
        if self.result_mode == "json":
            return client.call(spec.raw["name"], args, timeout=self.server_timeout)
        return client.call_text(
            spec.raw["name"], args,
            timeout=self.server_timeout, max_chars=self.max_result_chars,
            drop_keys=self.drop_result_keys,
        )

    async def _ainvoke(self, llm_name, kwargs):
        return await asyncio.to_thread(self._invoke, llm_name, kwargs)

    def _wrap(self, fn_kind):
        """把同步/异步调用包成「出错也返回文本」的安全版本。"""
        spec_name = fn_kind

        def call(**_kwargs):
            try:
                out = self._invoke(spec_name, _kwargs)
            except MCPError as e:
                if self.raise_on_error:
                    raise
                return json.dumps(e.to_dict(), ensure_ascii=False)
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

        async def acall(**_kwargs):
            try:
                out = await self._ainvoke(spec_name, _kwargs)
            except MCPError as e:
                if self.raise_on_error:
                    raise
                return json.dumps(e.to_dict(), ensure_ascii=False)
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

        return call, acall

    # -- 产出 LangChain 工具 ------------------------------------------------
    def tools(self, refresh=False):
        if self._tools is not None and not refresh:
            return self._tools
        require_langchain()
        out = []
        for spec in self.specs(refresh=refresh):
            llm_name = spec.llm_name()
            model, back_map = build_args_model(spec)
            self._back_maps[llm_name] = back_map
            self._routes[llm_name] = (spec.server, spec.raw["name"])
            func, coro = self._wrap(llm_name)
            desc = spec.description or spec.raw["name"]
            if self.tag_server and spec.server:
                desc = "【来源：%s】%s" % (spec.server, desc)
            out.append(
                StructuredTool(
                    name=llm_name,
                    description=desc[:1024],
                    args_schema=model,
                    func=func,
                    coroutine=coro,
                    metadata={
                        "mcp_server": spec.server,
                        "mcp_tool": spec.raw["name"],
                        "mcp_original_name": spec.name,
                    },
                )
            )
        self._tools = out
        return out

    def tool_map(self):
        """{llm_name: (server, tool)}，排查「模型到底调了啥」时很有用。"""
        self.tools()
        return dict(self._routes)

    def close(self):
        hub = getattr(self.target, "close", None)
        if callable(hub):
            hub.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def build_tools(target, **kwargs):
    """一行拿到 List[BaseTool]，直接喂给 create_react_agent / ToolNode。"""
    return McpToolkit(target, **kwargs).tools()


def tools_prompt(target, tools=None, *, header=None, desc_limit=900, **kwargs):
    """生成 system prompt 里的工具说明段。传了 tools 就按工具顺序渲染，避免名字对不上。"""
    kit = McpToolkit(target, **kwargs)
    if tools is None:
        return kit.prompt(header=header, desc_limit=desc_limit)
    by_name = {s.llm_name(): s for s in kit.specs()}
    ordered = []
    for t in tools:
        spec = by_name.get(getattr(t, "name", t))
        if spec is not None:
            ordered.append(spec)
    return describe_tools(ordered or kit.specs(), header=header, desc_limit=desc_limit)


def as_langgraph_node(kit_or_target, *, node_name="mcp_tools", **kwargs):
    """给「不方便用 ToolNode」的图返回一个可直接 add_node 的异步函数。

    节点输入 {"tool": "工具名", "arguments": {...}}，输出 {"result": "..."}。
    """
    kit = kit_or_target if isinstance(kit_or_target, McpToolkit) else McpToolkit(kit_or_target, **kwargs)

    async def node(state):
        name = state.get("tool") or state.get("name")
        args = state.get("arguments") or state.get("args") or {}
        if not name:
            return {"result": json.dumps({"error": "缺少 tool 字段"}, ensure_ascii=False)}
        tool = next((t for t in kit.tools() if t.name == name), None)
        if tool is None:
            return {"result": json.dumps(
                {"error": "未知工具 %s" % name, "available": [t.name for t in kit.tools()]},
                ensure_ascii=False)}
        result = await tool.ainvoke(args)
        return {"result": result}

    node.__name__ = node_name
    return node


__all__ = [
    "LANGCHAIN_AVAILABLE",
    "McpToolkit",
    "build_tools",
    "tools_prompt",
    "as_langgraph_node",
    "build_args_model",
    "require_langchain",
    "ToolSpec",
]
