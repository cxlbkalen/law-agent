"""原子客户端：一个 endpoint = 一个实例，自带连接、自描述、可任意挂载。

「原子」指四件事：
  1. **不绑定服务**：构造时只给一个 endpoint（或一条 ServerConfig），没有任何厂商硬编码
  2. **不依赖全局状态**：不读环境、不落盘、不注册单例；import 本模块不产生任何网络行为
  3. **可拆到工具粒度**：`atom.tool("xxx")` 拿出一个标准 StructuredTool，能挂进任何图，
     也能和别的框架自带工具混在同一个 ToolNode 里
  4. **可复制、可丢弃**：`clone()` 造独立会话给并发 worker，`close()` 之后不留残余

    from mcpkit import MCPAtom

    atom = MCPAtom("https://mcp.wenshucha.com/mcp", headers={"x-api-key": "..."})
    atom.list_tools()                                    # 只是描述，不耗业务配额
    atom.call("search_judgments", {"q": "违约金", "pageSize": 2})

和 MCPHub 的分工：Atom 是单元，Hub 是「多个 Atom 的组合路由」。只接一家就别用 Hub。
"""

import json as _json

from .client import MCPClient, ServerConfig
from .errors import MCPConfigError, MCPToolError
from .tools import describe_tools, load_tool_specs


def _guess_name(url):
    """从 endpoint 猜一个短名字：mcp.wenshucha.com → wenshucha。"""
    if not url:
        return "mcp"
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    parts = [p for p in host.split(".") if p and p not in ("www", "mcp", "api")]
    return parts[0] if parts else "mcp"


class MCPAtom:
    """单个 MCP 服务的原子客户端。构造不连网，第一次列工具 / 调用才握手。"""

    def __init__(self, target=None, *, headers=None, transport=None, command=None, args=None,
                 env=None, cwd=None, name=None, timeout=None, retries=None, max_result_chars=None,
                 debug=None, protocol_version=None):
        """
        target 可以是：
          - endpoint 字符串（默认 http 传输）
          - ServerConfig
          - 配置 dict（等同 MCPAtom.from_dict）
          - None（此时必须给 command，走 stdio）
        """
        cfg = self._build_config(
            target, headers=headers, transport=transport, command=command, args=args, env=env,
            cwd=cwd, name=name, timeout=timeout, retries=retries,
            max_result_chars=max_result_chars, debug=debug,
        )
        self._client = MCPClient(cfg)
        if protocol_version:
            self._client.protocol_version = protocol_version
        self._kit = None
        self._specs = None

    @staticmethod
    def _build_config(target, **kw):
        if isinstance(target, ServerConfig):
            return target
        if isinstance(target, dict):
            return ServerConfig.from_dict(target)
        url = target if isinstance(target, str) else None
        transport = kw.get("transport") or ("stdio" if kw.get("command") else "http")
        cfg_kw = {k: v for k, v in kw.items() if v is not None}
        cfg_kw["transport"] = transport
        if url:
            cfg_kw["url"] = url
        cfg_kw["name"] = cfg_kw.pop("name", None) or _guess_name(url or kw.get("command") or "")
        return ServerConfig(**cfg_kw)

    # -- 构造快捷方式 ------------------------------------------------------
    @classmethod
    def http(cls, url, *, headers=None, **kw):
        return cls(url, headers=headers, transport="http", **kw)

    @classmethod
    def stdio(cls, command, *, args=None, env=None, cwd=None, name=None, **kw):
        return cls(None, transport="stdio", command=command, args=args, env=env, cwd=cwd,
                   name=name or _guess_name(command), **kw)

    @classmethod
    def from_dict(cls, data):
        """data 可以是 ServerConfig / dict / 单元素 list。"""
        return cls(ServerConfig.from_dict(data))

    @classmethod
    def from_file(cls, path, server=None):
        """从多服务配置文件里取一个；不指定 server 时取第一个。"""
        with open(path, "r", encoding="utf-8") as f:
            data = _json.load(f)
        servers = data.get("servers") if isinstance(data, dict) else data
        if not servers:
            raise MCPConfigError("配置文件里没有 servers：%s" % path)
        if server is None:
            return cls(ServerConfig.from_dict(servers[0]))
        for item in servers:
            if item.get("name") == server:
                return cls(ServerConfig.from_dict(item))
        raise MCPConfigError("配置里没有名为 %s 的服务" % server)

    # -- 身份 --------------------------------------------------------------
    @property
    def name(self):
        return self._client.config.name

    @property
    def config(self):
        return self._client.config

    @property
    def client(self):
        """需要底层能力（自定义 rpc 等）时直接拿 MCPClient。"""
        return self._client

    def __repr__(self):
        return "<MCPAtom %s>" % self._client.config

    # -- 生命周期 ----------------------------------------------------------
    def connect(self):
        return self._client.connect()

    def close(self):
        self._client.close()
        self._kit = None
        self._specs = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def clone(self):
        """复制一份独立会话（独立 transport / session id），给并发 worker 用。"""
        return MCPAtom(self._client.config)

    def clients_map(self):
        """给 mcpkit 内部统一解析用（与 MCPHub 同形）。"""
        return {self.name: self._client}

    # -- 描述 --------------------------------------------------------------
    def list_tools(self, refresh=False):
        return self._client.list_tools(refresh=refresh)

    def specs(self, refresh=False):
        """本服务的 ToolSpec 列表（单服务，不加 server 前缀）。"""
        if self._specs is None or refresh:
            self._specs = load_tool_specs(self._client, prefix_server=False)
        return self._specs

    def prompt(self, *, header=None, desc_limit=900):
        """可直接塞进 system prompt 的工具说明。"""
        return describe_tools(self.specs(), header=header, desc_limit=desc_limit)

    # -- 调用 --------------------------------------------------------------
    def call(self, tool, arguments=None, *, timeout=None):
        return self._client.call(tool, arguments, timeout=timeout)

    def call_text(self, tool, arguments=None, *, timeout=None, max_chars=None,
                  drop_keys=("_coverage",)):
        return self._client.call_text(tool, arguments, timeout=timeout,
                                      max_chars=max_chars, drop_keys=drop_keys)

    async def acall(self, tool, arguments=None, *, timeout=None):
        return await self._client.acall(tool, arguments, timeout=timeout)

    async def acall_text(self, tool, arguments=None, *, timeout=None, max_chars=None,
                         drop_keys=("_coverage",)):
        return await self._client.acall_text(tool, arguments, timeout=timeout,
                                             max_chars=max_chars, drop_keys=drop_keys)

    # -- 转成 LangChain / LangGraph 工具 ------------------------------------
    def toolkit(self, **kw):
        """新建一个 McpToolkit（要自定义参数时用；默认实例走 tools() 的缓存）。"""
        from .langgraph_adapter import McpToolkit
        kw.setdefault("prefix_server", False)
        return McpToolkit(self._client, **kw)

    def _default_kit(self):
        if self._kit is None:
            self._kit = self.toolkit()
        return self._kit

    def tools(self, **kw):
        """全部工具 → List[StructuredTool]。"""
        if kw:
            return list(self.toolkit(**kw).tools())
        return list(self._default_kit().tools())

    def tool(self, name, **kw):
        """单个工具 → StructuredTool。最细的原子粒度，可单独挂进任何图。"""
        tools = self.tools(**kw)
        for t in tools:
            if t.name == name or (t.metadata or {}).get("mcp_tool") == name:
                return t
        raise MCPToolError(
            "本服务没有名为 %s 的工具" % name, tool=name,
            detail="可用：%s" % ", ".join(t.name for t in tools),
        )

    def node(self, **kw):
        """一个可直接 add_node 的异步函数（不经 LLM 决策时用）。"""
        from .langgraph_adapter import as_langgraph_node
        return as_langgraph_node(self._client, **kw)
