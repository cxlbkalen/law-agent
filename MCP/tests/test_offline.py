"""离线自检：不联网、不花配额，验证 schema 归一化、参数校验、结果解析与 LangGraph 适配。

    python -m unittest discover -s tests -v
    （也可 python tests/test_offline.py）
"""

import asyncio
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcpkit import MCPClient, ServerConfig, load_config  # noqa: E402
from mcpkit.errors import MCPToolError  # noqa: E402
from mcpkit.tools import ToolSpec, describe_tools, normalize_schema, safe_tool_name  # noqa: E402
from mcpkit.transport import BaseTransport  # noqa: E402

FAKE_TOOLS = [
    {
        "name": "search",
        "description": "检索。",
        "inputSchema": {
            "properties": {
                "q": {"type": "string", "description": "关键词"},
                "size": {"type": ["integer", "null"], "description": "条数", "default": 3},
                "mode": {"type": "string", "enum": ["auto", "phrase"]},
                "中文键": {"type": "string"},
            },
            "required": ["q"],
        },
    },
    {"name": "ping", "description": "无参工具", "inputSchema": {"type": "object"}},
]


class FakeTransport(BaseTransport):
    """把所有请求吞掉，返回预设结果。"""

    def __init__(self, tools=FAKE_TOOLS, result=None, error=None):
        self.tools = tools
        self.result = result if result is not None else {"ok": True}
        self.error = error
        self.calls = []

    def rpc(self, method, params=None, *, notify=False, timeout=None, extra_headers=None):
        if notify:
            return None
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": 1, "result": {
                "protocolVersion": "2025-06-18", "serverInfo": {"name": "fake", "version": "0"}}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": 2, "result": {"tools": self.tools}}
        if method == "tools/call":
            self.calls.append(params)
            if self.error:
                return {"jsonrpc": "2.0", "id": 3, "result": {
                    "isError": True, "content": [{"type": "text", "text": self.error}]}}
            return {"jsonrpc": "2.0", "id": 3, "result": {
                "content": [{"type": "text", "text": json.dumps(self.result, ensure_ascii=False)}]}}
        raise AssertionError("未预期的 method：%s" % method)


def make_client(**kw):
    cfg = ServerConfig("fake", url="http://127.0.0.1:1/mcp")
    client = MCPClient(cfg)
    client._transport = FakeTransport(**kw)
    return client


class TestSchema(unittest.TestCase):
    def test_normalize_fills_defaults(self):
        s = normalize_schema({"properties": {"a": {"description": "x"}}, "required": ["a", "ghost"]})
        self.assertEqual(s["type"], "object")
        self.assertEqual(s["properties"]["a"]["type"], "string")
        self.assertEqual(s["required"], ["a"])  # 不存在的必填项被剔除

    def test_union_type_collapses(self):
        s = normalize_schema({"type": "object", "properties": {"n": {"type": ["null", "integer"]}}})
        self.assertEqual(s["properties"]["n"]["type"], "integer")

    def test_safe_name_converts_chinese(self):
        name = safe_tool_name("检索工具")
        self.assertRegex(name, r"^[a-zA-Z0-9_-]{1,64}$")

    def test_safe_name_keeps_legal(self):
        self.assertEqual(safe_tool_name("search_judgments"), "search_judgments")

    def test_prefix_only_when_requested(self):
        spec = ToolSpec("wenshucha", FAKE_TOOLS[0])
        self.assertEqual(spec.llm_name(), "search")
        self.assertEqual(spec.llm_name(prefix_server=True), "wenshucha__search")


class TestToolSpec(unittest.TestCase):
    def test_missing_required_raises(self):
        spec = ToolSpec("s", FAKE_TOOLS[0])
        with self.assertRaises(MCPToolError) as ctx:
            spec.check_arguments({"size": 5})
        self.assertIn("q", str(ctx.exception))

    def test_optional_placeholder_ok(self):
        spec = ToolSpec("s", FAKE_TOOLS[0])
        self.assertEqual(spec.check_arguments({"q": "x"}).get("q"), "x")

    def test_describe_mentions_required_mark(self):
        text = describe_tools([ToolSpec("s", FAKE_TOOLS[0])])
        self.assertIn("q*", text)
        self.assertIn("mode", text)


class TestClient(unittest.TestCase):
    def test_call_returns_parsed_json(self):
        c = make_client(result={"total": 2, "results": []})
        self.assertEqual(c.call("search", {"q": "x"})["total"], 2)
        self.assertEqual(c._transport.calls[0], {"name": "search", "arguments": {"q": "x"}})

    def test_iserror_raises_tool_error(self):
        c = make_client(error="参数错误")
        with self.assertRaises(MCPToolError):
            c.call("search", {"q": "x"})

    def test_call_text_truncates(self):
        c = make_client(result={"body": "判" * 500})
        out = c.call_text("search", {"q": "x"}, max_chars=100)
        self.assertLess(len(out), 200)
        self.assertIn("已截断", out)

    def test_call_text_drop_keys(self):
        c = make_client(result={"total": 1, "_coverage": {"corpus": "很多条"}})
        out = c.call_text("search", {"q": "x"}, drop_keys=("_coverage",))
        self.assertIn("total", out)
        self.assertNotIn("_coverage", out)
        self.assertIn("_coverage", c.call_text("search", {"q": "x"}))  # 不传则保留

    def test_async_wrapper(self):
        c = make_client(result={"ok": 1})
        self.assertEqual(asyncio.run(c.acall_text("ping"))[:20].strip()[0], "{")

    def test_config_env_expand(self):
        os.environ["MCPKIT_TEST_KEY"] = "secret"
        try:
            cfgs = load_config(inline=[{
                "name": "t", "url": "http://x/mcp",
                "headers": {"x-api-key": "${MCPKIT_TEST_KEY:-fallback}"},
            }])
            self.assertEqual(cfgs[0].headers["x-api-key"], "secret")
        finally:
            os.environ.pop("MCPKIT_TEST_KEY", None)

    def test_config_default_value(self):
        cfgs = load_config(inline=[{
            "name": "t", "url": "http://x/mcp",
            "headers": {"x-api-key": "${MCPKIT_MISSING_KEY:-demo}"},
        }])
        self.assertEqual(cfgs[0].headers["x-api-key"], "demo")

    def test_stdio_inferred_from_command(self):
        """只写 command 没写 transport，要自动走 stdio，不能报「http 缺少 url」。"""
        cfgs = load_config(inline=[{"name": "s", "command": "python", "args": ["x.py"]}])
        self.assertEqual(cfgs[0].transport, "stdio")

    def test_command_and_cwd_env_expand(self):
        os.environ["MCPKIT_PY"] = "python3"
        try:
            cfgs = load_config(inline=[{
                "name": "s", "command": "${MCPKIT_PY}", "cwd": "${MCPKIT_CWD_MISSING:-.}",
            }])
            self.assertEqual(cfgs[0].command, "python3")
            self.assertEqual(cfgs[0].cwd, ".")
        finally:
            os.environ.pop("MCPKIT_PY", None)


class TestMultiServer(unittest.TestCase):
    """多服务：路由、命名前缀、CLI 参数位置。"""

    CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "examples", "multi_server.json")

    def _hub(self):
        from mcpkit import MCPHub, ServerConfig
        hub = MCPHub([ServerConfig("a", url="http://127.0.0.1:1/mcp"),
                      ServerConfig("b", url="http://127.0.0.1:1/mcp")])
        for c in hub.clients.values():
            c._transport = FakeTransport()
        return hub

    def test_prefix_applied_when_multiple(self):
        from mcpkit.tools import load_tool_specs
        names = {s.llm_name() for s in load_tool_specs(self._hub())}
        self.assertIn("a__search", names)
        self.assertIn("b__search", names)

    def test_route_by_server(self):
        hub = self._hub()
        hub.call("search", {"q": "x"}, server="b")
        self.assertEqual(hub.clients["b"]._transport.calls[-1]["name"], "search")
        self.assertEqual(len(hub.clients["a"]._transport.calls), 0)

    def test_multi_server_config_loads(self):
        cfgs = load_config(path=self.CFG)
        self.assertEqual([c.name for c in cfgs], ["wenshucha", "localdemo"])
        self.assertEqual(cfgs[1].transport, "stdio")
        self.assertTrue(cfgs[1].args[0].endswith("local_stdio_server.py"))

    def test_cli_global_flags_both_positions(self):
        """--config 写在子命令前后都必须生效（argparse parents 会丢，已改用 SUPPRESS）。"""
        import contextlib
        import io

        from mcpkit import cli

        def run(argv):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(argv)
            return buf.getvalue()

        before = run(["--config", self.CFG, "servers"])
        after = run(["servers", "--config", self.CFG])
        self.assertEqual(before, after)
        self.assertIn("localdemo", after)
        self.assertIn("wenshucha", after)


class TestLangGraphAdapter(unittest.TestCase):
    def setUp(self):
        try:
            from mcpkit.langgraph_adapter import LANGCHAIN_AVAILABLE
        except Exception:
            self.skipTest("langchain-core 未安装")
        if not LANGCHAIN_AVAILABLE:
            self.skipTest("langchain-core 未安装")

    def test_tools_built_and_named(self):
        from mcpkit.langgraph_adapter import build_tools
        tools = build_tools(make_client(), prefix_server=None)
        self.assertEqual(len(tools), 2)
        self.assertEqual({t.name for t in tools}, {"search", "ping"})

    def test_args_schema_has_fields(self):
        from mcpkit.langgraph_adapter import McpToolkit
        tool = McpToolkit(make_client()).tools()[0]
        schema = tool.args_schema.model_json_schema()
        self.assertIn("q", schema["properties"])
        self.assertEqual(schema["required"], ["q"])

    def test_unknown_field_mapped_back(self):
        """schema 里非标识符字段名要能映射回服务端原名。"""
        from mcpkit.langgraph_adapter import McpToolkit
        client = make_client()
        kit = McpToolkit(client)
        tool = next(t for t in kit.tools() if t.name == "search")
        tool.invoke({"q": "x", "中文键": "值"})
        self.assertEqual(client._transport.calls[-1]["arguments"]["中文键"], "值")

    def test_error_becomes_text_not_exception(self):
        from mcpkit.langgraph_adapter import McpToolkit
        tool = McpToolkit(make_client(error="服务端拒绝")).tools()[0]
        out = tool.invoke({"q": "x"})
        self.assertIn("error", out)
        self.assertIn("服务端拒绝", out)

    def test_optional_none_dropped(self):
        from mcpkit.langgraph_adapter import McpToolkit
        client = make_client()
        tool = McpToolkit(client).tools()[0]
        tool.invoke({"q": "x", "size": None})
        self.assertNotIn("size", client._transport.calls[-1]["arguments"])

    def test_name_prefix_namespace(self):
        """宿主已有同名工具时，用 name_prefix 隔开。"""
        from mcpkit.langgraph_adapter import McpToolkit
        tools = McpToolkit(make_client(), name_prefix="law_").tools()
        self.assertEqual({t.name for t in tools}, {"law_search", "law_ping"})
        self.assertEqual(tools[0].metadata["mcp_tool"], "search")  # 路由仍指向真名

    def test_prompt_shows_prefixed_name(self):
        from mcpkit.langgraph_adapter import McpToolkit
        text = McpToolkit(make_client(), name_prefix="law_").prompt()
        self.assertIn("law_search", text)

    def test_mixed_toolnode(self):
        """MCP 工具和框架自带工具混在同一个 ToolNode 里必须都能跑。"""
        try:
            from langgraph.prebuilt import ToolNode
        except Exception:
            self.skipTest("langgraph 未安装")
        from langchain_core.messages import AIMessage
        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def local_calc(x: str) -> str:
            """本地工具，与 MCP 无关"""
            return "local:" + x

        from mcpkit import MCPAtom
        atom = MCPAtom("http://127.0.0.1:1/mcp", name="fake")
        atom._client._transport = FakeTransport(result={"ok": 1})
        tools = [local_calc] + atom.tools()

        # ToolNode 在新版 LangGraph 里需要 runtime，放进最小图里跑才贴近真实用法
        from langgraph.graph import END, START, MessagesState, StateGraph

        builder = StateGraph(MessagesState)
        builder.add_node("tools", ToolNode(tools))
        builder.add_edge(START, "tools")
        builder.add_edge("tools", END)
        graph = builder.compile()

        msg = AIMessage(content="", tool_calls=[
            {"name": "local_calc", "args": {"x": "1"}, "id": "c1"},
            {"name": "search", "args": {"q": "x"}, "id": "c2"},
        ])
        out = graph.invoke({"messages": [msg]})
        texts = [m.content for m in out["messages"]]
        self.assertTrue(any("local:1" in str(t) for t in texts))
        self.assertTrue(any('"ok"' in str(t) or "ok" in str(t) for t in texts))
        atom.close()


class TestAtom(unittest.TestCase):
    """原子层：一实例一服务，可 clone、可单工具挂载、无全局状态。"""

    def _atom(self, **kw):
        from mcpkit import MCPAtom
        atom = MCPAtom("http://127.0.0.1:1/mcp", name="fake")
        atom._client._transport = FakeTransport(**kw)
        self.addCleanup(atom.close)
        return atom

    def test_name_guessed_from_url(self):
        from mcpkit import MCPAtom
        self.assertEqual(MCPAtom("https://mcp.wenshucha.com/mcp").name, "wenshucha")
        self.assertEqual(MCPAtom("https://api.example.com/mcp").name, "example")

    def test_construct_does_not_connect(self):
        """原子实例构造时不能有任何网络行为。"""
        from mcpkit import MCPAtom
        atom = MCPAtom("http://127.0.0.1:9/mcp")
        self.assertIsNone(atom._client._transport)
        self.assertEqual(atom.client.server_info, {})

    def test_from_dict_and_stdio(self):
        from mcpkit import MCPAtom
        atom = MCPAtom.from_dict({"name": "s1", "command": "npx", "args": ["-y", "x"]})
        self.assertEqual(atom.config.transport, "stdio")
        self.assertEqual(atom.name, "s1")

    def test_call_and_call_text(self):
        atom = self._atom(result={"total": 3, "_coverage": {"a": 1}})
        self.assertEqual(atom.call("search", {"q": "x"})["total"], 3)
        text = atom.call_text("search", {"q": "x"})
        self.assertIn("total", text)
        self.assertNotIn("_coverage", text)  # 原子层默认剔除噪音字段

    def test_single_tool_atom(self):
        atom = self._atom()
        tool = atom.tool("search")
        self.assertEqual(tool.name, "search")
        self.assertEqual(tool.metadata["mcp_tool"], "search")

    def test_missing_tool_raises(self):
        atom = self._atom()
        with self.assertRaises(MCPToolError):
            atom.tool("nope")

    def test_clone_is_independent(self):
        atom = self._atom()
        twin = atom.clone()
        self.assertIsNot(twin.client, atom.client)
        self.assertEqual(twin.name, atom.name)

    def test_close_resets_cache(self):
        atom = self._atom()
        atom.specs()
        self.assertIsNotNone(atom._specs)
        atom.close()
        self.assertIsNone(atom._specs)
        self.assertIsNone(atom._kit)

    def test_clients_map_hook(self):
        atom = self._atom()
        self.assertEqual(list(atom.clients_map()), ["fake"])

    def test_atom_accepted_by_adapter(self):
        from mcpkit.langgraph_adapter import build_tools
        atom = self._atom()
        self.assertEqual({t.name for t in build_tools(atom)}, {"search", "ping"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
