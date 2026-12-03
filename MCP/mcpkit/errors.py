"""异常类型。

设计原则：所有对外可预期的失败都抛出 MCPError 的子类，Agent 层只需捕获 MCPError
就能拿到可读的错误信息（用于回填给 LLM），不必区分 urllib / json 的细节。
"""


class MCPError(Exception):
    """所有 MCP 相关错误的基类。"""

    #: 供 Agent / 日志使用的稳定错误码
    code = "mcp_error"

    def __init__(self, message, *, detail=None, status=None):
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.status = status

    def to_dict(self):
        d = {"code": self.code, "message": self.message}
        if self.status is not None:
            d["status"] = self.status
        if self.detail:
            d["detail"] = self.detail
        return d

    def __str__(self):
        return self.message


class MCPConfigError(MCPError):
    """配置缺项 / 类型不对（如缺少 url、transport 写了未知值）。"""

    code = "config_error"


class MCPTransportError(MCPError):
    """网络层失败：DNS、TLS、超时、连接被拒。"""

    code = "transport_error"


class MCPAuthError(MCPError):
    """401 / 403：令牌缺失、过期或未开通该服务。"""

    code = "auth_error"


class MCPProtocolError(MCPError):
    """协议层失败：握手无响应、SSE 帧里找不到回包、返回体不是 JSON-RPC。"""

    code = "protocol_error"


class MCPToolError(MCPError):
    """工具执行失败：JSON-RPC error，或工具返回 isError=true。"""

    code = "tool_error"

    def __init__(self, message, *, tool=None, detail=None, status=None):
        super().__init__(message, detail=detail, status=status)
        self.tool = tool

    def to_dict(self):
        d = super().to_dict()
        if self.tool:
            d["tool"] = self.tool
        return d
