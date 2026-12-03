"""mcpkit —— 面向 Agent 的 MCP 客户端内核。

设计目标
  1. 通用：不绑定任何一家服务，HTTP / stdio 两种传输、多家服务并存都走同一套接口
  2. 原子：一个 endpoint = 一个 MCPAtom 实例，无全局状态、可 clone、可只取一个工具
  3. 零依赖：内核只用标准库，装不装 LangChain 都能跑
  4. 好嵌：同步 / 异步双接口，直接塞进 LangGraph 节点或 LangChain 工具列表
  5. 省额度：惰性握手、结果截断、错误归一，避免把上下文和配额一次性烧掉

三层结构
    MCPAtom     一个服务，最小单元           ← 只接一家时用它
    MCPHub      多个服务的路由               ← 接多家时用它
    McpToolkit  工具 → LangChain 工具        ← 要挂进图时用它

最小用法
    from mcpkit import MCPAtom

    atom = MCPAtom("https://mcp.wenshucha.com/mcp", headers={"x-api-key": "..."})
    atom.list_tools()                                     # 列工具（不耗额度）
    atom.call_text("search_judgments", {"q": "竞业限制", "pageSize": 3})

接 LangGraph
    atom = MCPAtom.from_file("examples/wenshucha.json")
    tools = atom.tools()                   # 全部工具 → List[StructuredTool]
    only_one = atom.tool("search_judgments")  # 或只取一个，单独挂
"""

from .atom import MCPAtom
from .client import MCPClient, MCPHub, ServerConfig, load_config
from .errors import (
    MCPAuthError,
    MCPConfigError,
    MCPError,
    MCPProtocolError,
    MCPToolError,
    MCPTransportError,
)
from .tools import ToolSpec, load_tool_specs, normalize_schema
from .transport import DEFAULT_PROTOCOL_VERSION, HttpTransport, StdioTransport

__version__ = "1.1.0"

__all__ = [
    # 原子客户端
    "MCPAtom",
    # 组合层
    "MCPHub",
    "MCPClient",
    "ServerConfig",
    "load_config",
    # 工具描述
    "ToolSpec",
    "load_tool_specs",
    "normalize_schema",
    # 传输
    "HttpTransport",
    "StdioTransport",
    "DEFAULT_PROTOCOL_VERSION",
    # 异常
    "MCPError",
    "MCPConfigError",
    "MCPTransportError",
    "MCPAuthError",
    "MCPProtocolError",
    "MCPToolError",
]
