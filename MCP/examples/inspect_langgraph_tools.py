#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 LangGraph 适配层：不调模型，只看「工具转成了什么」。

    python examples/inspect_langgraph_tools.py                # 看工具声明
    python examples/inspect_langgraph_tools.py --invoke       # 顺带真调一次（耗 1 次配额）

等价于在 Agent 里做：
    tools = atom.tools()              # List[BaseTool]
    graph.add_node("tools", ToolNode(tools))
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcpkit import MCPAtom  # noqa: E402
from mcpkit.langgraph_adapter import LANGCHAIN_AVAILABLE  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wenshucha.json")


def _schema_dict(args_schema):
    """兼容 pydantic v1（.schema）与 v2（.model_json_schema）。"""
    if args_schema is None:
        return {}
    if hasattr(args_schema, "model_json_schema"):
        return args_schema.model_json_schema()
    if hasattr(args_schema, "schema"):
        return args_schema.schema()
    return args_schema if isinstance(args_schema, dict) else {}


def main():
    if not LANGCHAIN_AVAILABLE:
        sys.exit("未安装 langchain-core。先执行：pip install langchain-core langgraph")

    atom = MCPAtom.from_file(CONFIG)
    kit = atom.toolkit(result_mode="text")
    try:
        tools = kit.tools()
        print("工具数：%d\n" % len(tools))
        for t in tools:
            print("● %s" % t.name)
            print("  描述：%s" % (t.description or "")[:150].replace("\n", " "))
            print("  元数据：%s" % t.metadata)
            schema = _schema_dict(t.args_schema)
            if isinstance(schema, dict):
                props = schema.get("properties") or {}
                req = schema.get("required") or []
                for key, val in props.items():
                    tname = (val.get("type") or (val.get("anyOf") and "optional") or "any")
                    print("    - %s%s (%s)" % (key, "*" if key in req else "", tname))
            print()

        print("路由表（模型名 → 服务端真实工具）：")
        for name, (server, tool) in kit.tool_map().items():
            print("  %-24s → %s / %s" % (name, server, tool))

        if "--invoke" in sys.argv:
            print("\n" + "=" * 60)
            target = atom.tool("search_judgments")
            out = asyncio.run(target.ainvoke({"q": "竞业限制", "pageSize": 1}))
            print("调用 %s 返回 %d 字符：\n%s" % (target.name, len(out), out[:500]))
    finally:
        atom.close()


if __name__ == "__main__":
    main()
