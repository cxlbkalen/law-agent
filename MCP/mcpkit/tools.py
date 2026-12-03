"""把手 MCP 的 tools/list 结果翻译成 Agent 能用的工具描述。

三件事：
  1. 归一化 inputSchema（不少服务的 schema 不完整：缺 type、缺 properties、类型写成数组等）
  2. 生成安全函数名（OpenAI / LangChain 只接受 [a-zA-Z0-9_-]{1,64}，中文名必须转写）
  3. 生成给 LLM 看的工具清单文本 + function-calling 用的 JSON Schema

这里只做「描述」，不做「调用」——调用永远走 MCPClient。
"""

import re

from .errors import MCPConfigError, MCPToolError

_NAME_OK = re.compile(r"[^a-zA-Z0-9_-]+")
_JSON_TYPE_MAP = {
    "string": "string", "number": "number", "integer": "integer",
    "boolean": "boolean", "array": "array", "object": "object",
}


def normalize_schema(schema):
    """把 MCP 的 inputSchema 修成合法的 JSON Schema 对象。"""
    if not isinstance(schema, dict):
        schema = {}
    out = dict(schema)
    if out.get("type") not in _JSON_TYPE_MAP.values():
        out["type"] = "object"
    props = out.get("properties")
    if not isinstance(props, dict):
        props = {}
    cleaned = {}
    for key, val in props.items():
        if not isinstance(val, dict):
            val = {"type": "string", "description": str(val)}
        val = dict(val)
        # 类型可能被写成数组（如 ["string", "null"]），取第一个具体类型
        t = val.get("type")
        if isinstance(t, list):
            concrete = [x for x in t if x != "null"]
            val["type"] = concrete[0] if concrete else "string"
        elif t not in _JSON_TYPE_MAP.values():
            val["type"] = "string"
        # 枚举值有时塞在 items/enum 里，保真即可
        cleaned[key] = val
    out["properties"] = cleaned
    req = out.get("required")
    out["required"] = [k for k in req if k in cleaned] if isinstance(req, list) else []
    # 某些服务给的 additionalProperties 是字符串，会被严格校验器拒绝
    if not isinstance(out.get("additionalProperties"), bool):
        out.pop("additionalProperties", None)
    return out


def safe_tool_name(name, *, max_len=64):
    """把任意工具名转成 LLM 侧可用的函数名；不合法就补前缀。"""
    cleaned = _NAME_OK.sub("_", (name or "").strip()).strip("_")
    if not cleaned:
        # 全是中文等非 ASCII 字符：退化成哈希，保证唯一且稳定
        cleaned = "tool_" + format(abs(hash(name or "")) % (10 ** 8), "08d")
    if cleaned[0].isdigit():
        cleaned = "t_" + cleaned
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_")
    return cleaned


def _type_text(prop):
    t = prop.get("type") or "string"
    if t == "array":
        item = prop.get("items") or {}
        inner = item.get("type") or "any"
        return "%s<%s>" % (t, inner)
    if prop.get("enum"):
        return "%s(%s)" % (t, "|".join(str(x) for x in prop["enum"]))
    return t


def _clip(text, limit):
    """按句子边界截断，避免把工具说明从半句中间切开（模型读了更糊涂）。"""
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    window = text[:limit]
    cut = max(window.rfind("。"), window.rfind("；"), window.rfind("，"), window.rfind("."))
    if cut >= limit * 0.6:
        return window[:cut + 1]
    return window.rstrip() + "…"


class ToolSpec:
    """单个 MCP 工具的元信息，可直接转成 LangChain / OpenAI 的工具声明。"""

    __slots__ = ("server", "raw", "name", "description", "input_schema", "use_prefix", "name_prefix")

    def __init__(self, server, raw, *, use_prefix=False, name_prefix=""):
        if not isinstance(raw, dict) or not raw.get("name"):
            raise MCPConfigError("工具描述缺少 name：%r" % (raw,))
        self.server = server
        self.raw = raw
        self.name = raw["name"]
        self.description = re.sub(r"\s+", " ", raw.get("description") or "").strip()
        self.input_schema = normalize_schema(raw.get("inputSchema"))
        self.use_prefix = bool(use_prefix) and bool(server)
        # 调用方自定义的命名空间前缀，用来避开宿主已占用的工具名
        self.name_prefix = name_prefix or ""

    # -- 命名 --------------------------------------------------------------
    @property
    def qualified_name(self):
        """带服务前缀的名字，多家服务同名工具时用它区分。"""
        return "%s__%s" % (self.server, self.name) if self.use_prefix else self.name

    def llm_name(self, *, prefix_server=None):
        """给 LLM 的函数名（合法、唯一、可逆地映射回 (server, tool)）。

        prefix_server=None 时跟随构造参数；显式传 True/False 可强制覆盖。
        """
        use = self.use_prefix if prefix_server is None else bool(prefix_server)
        base = "%s__%s" % (self.server, self.name) if (use and self.server) else self.name
        return safe_tool_name(self.name_prefix + base)

    @property
    def display_name(self):
        """给人看 / 写进提示词的名字。与 llm_name 不一致时会在 describe 里注明函数名。"""
        return self.name_prefix + self.qualified_name

    # -- 参数 --------------------------------------------------------------
    @property
    def properties(self):
        return self.input_schema.get("properties") or {}

    @property
    def required(self):
        return self.input_schema.get("required") or []

    def check_arguments(self, arguments):
        """轻量校验：缺必填参数时抛出可读错误，方便模型自我纠正。"""
        args = arguments or {}
        if not isinstance(args, dict):
            raise MCPToolError("工具 %s 的参数必须是对象，收到 %r" % (self.name, type(args).__name__), tool=self.name)
        missing = [k for k in self.required if args.get(k) in (None, "")]
        if missing:
            hints = []
            for k in missing:
                desc = (self.properties.get(k) or {}).get("description") or ""
                hints.append("%s（%s）" % (k, desc[:60]) if desc else k)
            raise MCPToolError(
                "工具 %s 缺少必填参数：%s" % (self.name, "、".join(hints)), tool=self.name
            )
        return args

    def example_arguments(self):
        """给一个可读的参数骨架，放在提示词里能显著降低模型瞎猜的概率。"""
        args = {}
        for key, prop in self.properties.items():
            t = prop.get("type") or "string"
            if prop.get("enum"):
                args[key] = prop["enum"][0]
            elif t in ("integer", "number"):
                args[key] = 1
            elif t == "boolean":
                args[key] = False
            elif t == "array":
                args[key] = []
            elif t == "object":
                args[key] = {}
            else:
                args[key] = "…"
        return args

    # -- 导出 --------------------------------------------------------------
    def to_function_schema(self):
        """OpenAI tools / function-calling 格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.llm_name(),
                "description": self.description or self.name,
                "parameters": self.input_schema,
            },
        }

    def to_langchain_schema(self):
        """LangChain StructuredTool 的 args_schema：先用 dict 形式，适配层会转成 pydantic 模型。"""
        return {
            "title": self.llm_name(),
            "description": self.description or self.name,
            "type": "object",
            "properties": self.properties,
            "required": self.required,
        }

    def describe(self, *, indent="  ", desc_limit=400):
        """一段人 / LLM 都能读的工具说明。"""
        req = set(self.required)
        head = "● %s" % self.display_name
        if self.llm_name() != self.display_name:
            head += "（函数名：%s）" % self.llm_name()
        lines = [head]
        if self.description:
            lines.append(indent + _clip(self.description, desc_limit))
        if self.properties:
            for key, prop in self.properties.items():
                desc = re.sub(r"\s+", " ", prop.get("description") or "").strip()
                mark = "*" if key in req else ""
                piece = "%s- %s%s : %s" % (indent, key, mark, _type_text(prop))
                if desc:
                    piece += " —— " + desc[:100]
                lines.append(piece)
        else:
            lines.append(indent + "（无参数）")
        return "\n".join(lines)

    def __repr__(self):
        return "<ToolSpec %s/%s>" % (self.server or "-", self.name)


def load_tool_specs(target, *, only=None, exclude=None, prefix_server=None, name_prefix=""):
    """从 MCPClient 或 MCPHub 读出全部工具，转成 ToolSpec 列表。

    only / exclude：按工具名过滤（写 name 或 "server/tool" 都行）
    prefix_server：True 强制加服务前缀；默认多服务时自动加，单服务不加
    name_prefix：统一给 LLM 侧函数名加命名空间前缀，避免与宿主已有工具撞名
    """
    clients = _as_client_map(target)
    if prefix_server is None:
        prefix_server = len(clients) > 1

    allow = _to_set(only)
    deny = _to_set(exclude)
    specs = []
    for server, client in clients.items():
        raw_tools = client.list_tools()
        for raw in raw_tools:
            name = raw.get("name")
            if allow and name not in allow and "%s/%s" % (server, name) not in allow:
                continue
            if name in deny or "%s/%s" % (server, name) in deny:
                continue
            spec = ToolSpec(server, raw, use_prefix=prefix_server, name_prefix=name_prefix)
            specs.append(spec)
    if not specs:
        raise MCPConfigError("过滤后没有任何工具可用（only=%s, exclude=%s）" % (only, exclude))
    return specs


def _as_client_map(target):
    """把 MCPAtom / MCPHub / MCPClient / 配置 dict 统一成 {server_name: client}。"""
    from .client import MCPClient, MCPHub, load_config

    hook = getattr(target, "clients_map", None)  # MCPAtom / MCPHub 都实现了这个钩子
    if callable(hook):
        return dict(hook())
    if isinstance(target, MCPHub):
        return dict(target.clients)
    if isinstance(target, MCPClient):
        return {target.config.name: target}
    if isinstance(target, (dict, list)):
        hub = MCPHub(load_config(inline=target))
        return dict(hub.clients)
    if isinstance(target, str):
        hub = MCPHub(load_config(path=target))
        return dict(hub.clients)
    raise MCPConfigError("无法识别的 MCP 目标：%s" % type(target).__name__)


def _to_set(value):
    if not value:
        return set()
    if isinstance(value, str):
        return {value}
    return set(value)


def describe_tools(specs, *, header=None, desc_limit=600):
    """把一批 ToolSpec 渲染成可直接塞进 system prompt 的文本。"""
    if not specs:
        return ""
    servers = []
    for s in specs:
        if s.server and s.server not in servers:
            servers.append(s.server)
    lines = []
    if header:
        lines.append(header)
    if len(servers) > 1:
        lines.append("可用服务：%s（工具名前的 xxx__ 表示所属服务）" % "、".join(servers))
    for s in specs:
        lines.append("")
        lines.append(s.describe(desc_limit=desc_limit))
    return "\n".join(lines).strip()
