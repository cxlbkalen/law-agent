"""MCP 客户端内核：配置 → 连接 → 握手 → 列工具 → 调工具。

特点：
  - 配置驱动，HTTP / stdio 两种传输同一套调用方式（便于在 Agent 里混用多家服务）
  - 惰性握手：第一次列工具或调用时才 initialize，避免浪费一次配额
  - 结果归一：把 MCP 的 content[] 摊平成文本，并按 max_result_chars 截断，
    防止一次检索把 Agent 的上下文塞满
  - 同步 / 异步双接口：异步用 asyncio.to_thread 包一层，不引入额外依赖
"""

import asyncio
import json
import os
import re
import threading

from .errors import MCPConfigError, MCPProtocolError, MCPToolError
from .transport import DEFAULT_PROTOCOL_VERSION, HttpTransport, StdioTransport

_ENV_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}$")


def _expand_env(value):
    """把 "${VAR}" / "${VAR:-default}" 替换成环境变量值。"""
    if not isinstance(value, str):
        return value
    m = _ENV_RE.match(value.strip())
    if not m:
        return value
    name, default = m.group(1), m.group(2)
    got = os.environ.get(name)
    return got if got else (default if default is not None else "")


class ServerConfig:
    """单个 MCP 服务的配置。可用 dict 直接构造，也可从 JSON 文件读。"""

    __slots__ = ("name", "transport", "url", "headers", "command", "args", "env", "cwd",
                 "timeout", "retries", "max_result_chars", "debug")

    def __init__(self, name, transport=None, url=None, headers=None,
                 command=None, args=None, env=None, cwd=None, timeout=60, retries=2,
                 max_result_chars=8000, debug=False):
        self.name = name
        # 没写 transport 就按配置形状推断：有 command 没 url → stdio，其余 → http
        self.transport = (transport or ("stdio" if command and not url else "http")).lower()
        self.url = url
        self.headers = dict(headers or {})
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.cwd = cwd or None   # stdio 子进程的工作目录；相对路径的 server 脚本靠它定位
        self.timeout = int(timeout)
        self.retries = int(retries)
        self.max_result_chars = int(max_result_chars)
        self.debug = bool(debug)
        if self.transport not in ("http", "stdio"):
            raise MCPConfigError("transport 只支持 http / stdio，收到：%s（服务：%s）" % (transport, name))
        if self.transport == "http" and not self.url:
            raise MCPConfigError("http 型服务缺少 url：%s" % name)
        if self.transport == "stdio" and not self.command:
            raise MCPConfigError("stdio 型服务缺少 command：%s" % name)

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict):
            raise MCPConfigError("服务配置必须是对象，收到：%r" % (d,))
        if not d.get("name"):
            raise MCPConfigError("服务配置缺少 name")
        items = {k: v for k, v in d.items() if k in cls.__slots__}
        items.setdefault("name", d["name"])
        for key in ("headers", "env"):
            if isinstance(items.get(key), dict):
                items[key] = {k: _expand_env(v) for k, v in items[key].items()}
        if isinstance(items.get("args"), list):
            items["args"] = [_expand_env(x) for x in items["args"]]
        for key in ("url", "command", "cwd"):
            if isinstance(items.get(key), str):
                items[key] = _expand_env(items[key])
        return cls(**items)

    def __repr__(self):
        target = self.url if self.transport == "http" else "%s %s" % (self.command, " ".join(self.args))
        return "<ServerConfig %s [%s] %s>" % (self.name, self.transport, target)


def load_config(path=None, *, inline=None):
    """读配置。

    path：JSON 文件，格式 {"servers": [...]} 或直接是 server 数组
    inline：直接给 dict / list（方便在代码里写死，比如只接文书查）
    """
    if inline is not None:
        data = inline
    elif path:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        raise MCPConfigError("需要 path 或 inline 之一")

    servers = data.get("servers") if isinstance(data, dict) else data
    if not servers:
        raise MCPConfigError("配置里没有 servers")
    return [ServerConfig.from_dict(s) for s in servers]


class MCPClient:
    """单个 MCP 服务的客户端。线程安全（同一实例可被多线程复用）。"""

    def __init__(self, config, *, protocol_version=DEFAULT_PROTOCOL_VERSION):
        if isinstance(config, dict):
            config = ServerConfig.from_dict(config)
        self.config = config
        self.protocol_version = protocol_version
        self.server_info = {}
        self._transport = None
        self._tools = None
        self._init_lock = threading.Lock()

    # -- 生命周期 ----------------------------------------------------------
    def _ensure_transport(self):
        if self._transport is not None:
            return self._transport
        cfg = self.config
        if cfg.transport == "http":
            self._transport = HttpTransport(
                cfg.url, cfg.headers, timeout=cfg.timeout, retries=cfg.retries, debug=cfg.debug,
            )
        else:
            self._transport = StdioTransport(
                cfg.command, cfg.args, cfg.env, cwd=cfg.cwd, timeout=cfg.timeout, debug=cfg.debug,
            )
        return self._transport

    def connect(self):
        """显式握手；重复调用无副作用。"""
        if self.server_info:
            return self.server_info
        with self._init_lock:
            if self.server_info:
                return self.server_info
            tr = self._ensure_transport()
            msg = tr.rpc("initialize", {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "mcpkit", "version": "1.0.0"},
            })
            if not msg or "result" not in msg:
                raise MCPProtocolError("initialize 未返回 result", detail=json.dumps(msg, ensure_ascii=False)[:300])
            self.protocol_version = msg["result"].get("protocolVersion") or self.protocol_version
            self.server_info = msg["result"].get("serverInfo") or {}
            tr.rpc("notifications/initialized", notify=True, timeout=min(10, self.config.timeout))
            return self.server_info

    def close(self):
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        self.server_info = {}
        self._tools = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    # -- 工具 --------------------------------------------------------------
    def list_tools(self, refresh=False):
        if self._tools is not None and not refresh:
            return self._tools
        self.connect()
        msg = self._transport.rpc("tools/list", {})
        tools = ((msg or {}).get("result") or {}).get("tools") or []
        if not tools:
            raise MCPProtocolError("服务端没有返回任何工具（%s）" % self.config.name)
        self._tools = tools
        return tools

    def get_tool(self, name):
        for t in self.list_tools():
            if t.get("name") == name:
                return t
        raise MCPToolError("服务端没有名为 %s 的工具" % name, tool=name,
                           detail="可用工具：%s" % ", ".join(t.get("name", "?") for t in self.list_tools()))

    def call(self, name, arguments=None, *, timeout=None):
        """调用工具，返回结构化结果（dict）。

        工具把 JSON 放在 content[0].text 里是常见做法，这里会尝试 json.loads；
        解析不了就返回 {"_text": 原文}，让上层自行处理。
        """
        self.connect()
        msg = self._transport.rpc("tools/call", {"name": name, "arguments": arguments or {}},
                                  timeout=timeout or self.config.timeout)
        if msg is None:
            raise MCPProtocolError("工具 %s 未返回结果" % name, status=None)
        if msg.get("error"):
            err = msg["error"] or {}
            raise MCPToolError("工具 %s 报错：%s" % (name, err.get("message")),
                               tool=name, detail=json.dumps(err, ensure_ascii=False)[:300])
        result = msg.get("result") or {}
        text = "\n".join(
            c.get("text", "") for c in (result.get("content") or []) if c.get("type") == "text"
        ).strip()
        if result.get("isError"):
            raise MCPToolError("工具 %s 返回错误：%s" % (name, text[:300]), tool=name, detail=text[:1000])
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"_text": text}
        if result.get("structuredContent"):
            return result["structuredContent"]
        return {}

    def call_text(self, name, arguments=None, *, timeout=None, max_chars=None, drop_keys=None):
        """调用工具并把结果压成一段文本（给 LLM 用）。超长会被截断并标注。

        drop_keys：序列化前剔除的顶层字段，用来去掉每次重复的元数据块
        （例如文书查的 _coverage 是数据口径说明，每条结果都带一份，纯占上下文）。
        """
        data = self.call(name, arguments, timeout=timeout)
        if isinstance(data, dict) and drop_keys:
            data = {k: v for k, v in data.items() if k not in drop_keys}
        if isinstance(data, dict) and set(data.keys()) == {"_text"}:
            text = data["_text"]
        else:
            text = json.dumps(data, ensure_ascii=False, indent=2)
        limit = max_chars or self.config.max_result_chars
        if len(text) > limit:
            text = text[:limit] + "\n…（结果已截断，原长 %d 字符；可收紧查询条件）" % len(text)
        return text

    # -- 异步封装（LangGraph 节点里可直接 await） ---------------------------
    async def acall(self, name, arguments=None, *, timeout=None):
        return await asyncio.to_thread(self.call, name, arguments, timeout=timeout)

    async def acall_text(self, name, arguments=None, *, timeout=None, max_chars=None, drop_keys=None):
        return await asyncio.to_thread(self.call_text, name, arguments,
                                       timeout=timeout, max_chars=max_chars, drop_keys=drop_keys)


class MCPHub:
    """管理多个 MCP 客户端，按「服务名」路由，便于一个 Agent 接多家数据源。"""

    def __init__(self, configs):
        self.clients = {}
        for cfg in configs:
            if cfg.name in self.clients:
                raise MCPConfigError("服务名重复：%s" % cfg.name)
            self.clients[cfg.name] = MCPClient(cfg)

    @classmethod
    def from_file(cls, path):
        return cls(load_config(path=path))

    @classmethod
    def from_dicts(cls, server_dicts):
        return cls(load_config(inline=server_dicts))

    def client(self, name=None):
        """取客户端；只配了一个服务时可以省略 name。"""
        if name is None:
            if len(self.clients) != 1:
                raise MCPConfigError("配置了多个服务，必须指定 name：%s" % ", ".join(self.clients))
            return next(iter(self.clients.values()))
        if name not in self.clients:
            raise MCPConfigError("没有名为 %s 的服务（已有：%s）" % (name, ", ".join(self.clients)))
        return self.clients[name]

    def clients_map(self):
        """与 MCPAtom 同形的钩子，便于上层统一解析。"""
        return dict(self.clients)

    def call(self, tool, arguments=None, *, server=None, **kw):
        return self.client(server).call(tool, arguments, **kw)

    def call_text(self, tool, arguments=None, *, server=None, **kw):
        return self.client(server).call_text(tool, arguments, **kw)

    async def acall_text(self, tool, arguments=None, *, server=None, **kw):
        return await self.client(server).acall_text(tool, arguments, **kw)
    def close(self):
        for c in self.clients.values():
            c.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
