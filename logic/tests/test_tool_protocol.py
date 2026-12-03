# -*- coding: utf-8 -*-
"""工具契约测试：单个工具长什么样，测试与 MCP 适配器对着同一份声明写。"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")

from agent_context.tools import ToolBox, ToolLike, ToolResult, is_tool  # noqa: E402


class WeatherTool:
    """按 ToolLike 契约写的工具，不继承任何类。"""

    name = "weather"
    description = "查询城市天气"

    def schema(self) -> dict:
        return {"type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"]}

    def invoke(self, arguments: dict) -> ToolResult:
        return ToolResult(ok=True, text=f"{arguments.get('city', '?')}：晴")


class BrokenTool:
    name = "broken"
    description = "缺 schema 和 invoke"


class ToolProtocolTest(unittest.TestCase):
    def test_contract_recognizes_shape(self):
        self.assertTrue(is_tool(WeatherTool()))
        self.assertIsInstance(WeatherTool(), ToolLike)
        self.assertFalse(is_tool(BrokenTool()))

    def test_toolbox_uses_contract_tool(self):
        box = ToolBox(source=WeatherTool())
        self.assertIn("weather", box.names())
        sc = box.schemas()[0]["function"]
        self.assertEqual(sc["description"], "查询城市天气")
        self.assertEqual(sc["parameters"]["required"], ["city"])

    def test_single_arg_invoke_is_called(self):
        box = ToolBox(source=WeatherTool())
        rec = box.invoke("weather", {"city": "北京"})
        self.assertTrue(rec.ok)
        self.assertEqual(rec.result, "北京：晴")

    def test_list_source_can_be_invoked_too(self):
        """列表形式的工具源：既枚举得出，也调得动。"""
        box = ToolBox(source=[WeatherTool()])
        rec = box.invoke("weather", {"city": "上海"})
        self.assertTrue(rec.ok, rec.error)
        self.assertEqual(rec.result, "上海：晴")

    def test_legacy_mcp_invoke_still_works(self):
        class Legacy:
            name = "legacy"
            description = "老式双参调用"

            def schema(self):
                return {}

            def invoke(self, name, arguments):
                return f"{name}:{arguments.get('x')}"

        box = ToolBox(source=Legacy())
        rec = box.invoke("legacy", {"x": 1})
        self.assertTrue(rec.ok)
        self.assertIn("legacy:1", rec.result)

    def test_broken_schema_does_not_break_enumeration(self):
        class BadSchema(WeatherTool):
            def schema(self):
                raise RuntimeError("schema 炸了")

        box = ToolBox(source=BadSchema())
        self.assertIn("weather", box.names())


if __name__ == "__main__":
    unittest.main(verbosity=2)
