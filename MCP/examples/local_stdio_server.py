#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一个 60 行的极简 MCP server（stdio 传输），用来证明 mcpkit 不只能连文书查。

它和文书查没有任何关系：没有 HTTP、没有鉴权，只按 MCP 协议读 stdin 写 stdout。

    echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | python examples/local_stdio_server.py

被 mcpkit 连：

    from mcpkit import MCPAtom
    atom = MCPAtom.stdio("python", args=["examples/local_stdio_server.py"])
    atom.list_tools()
    atom.call_text("add", {"a": 2, "b": 3})

（这份代码故意写得很朴素：MCP 的 tools 能力只有 initialize / tools/list / tools/call 三个方法。）
"""

import json
import sys
import time

PROTOCOL = "2025-06-18"

TOOLS = [
    {
        "name": "echo",
        "description": "原样回显一段文本，用于连通性测试。",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "要回显的文本"}},
            "required": ["text"],
        },
    },
    {
        "name": "add",
        "description": "两个整数相加。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "第一个加数"},
                "b": {"type": "integer", "description": "第二个加数"},
            },
            "required": ["a", "b"],
        },
    },
    {
        "name": "now",
        "description": "返回服务器当前时间（带时区）。",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def result_text(text):
    return {"content": [{"type": "text", "text": text}]}


def call_tool(name, args):
    if name == "echo":
        return result_text(args.get("text", ""))
    if name == "add":
        try:
            return result_text(str(int(args["a"]) + int(args["b"])))
        except (KeyError, TypeError, ValueError):
            return {"isError": True, "content": [{"type": "text", "text": "a / b 必须是整数"}]}
    if name == "now":
        return result_text(time.strftime("%Y-%m-%d %H:%M:%S %z"))
    return {"isError": True, "content": [{"type": "text", "text": "未知工具：%s" % name}]}


def handle(msg):
    """返回要写回 stdout 的对象；通知类消息返回 None。"""
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "local-stdio-demo", "version": "1.0.0"},
        }}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        return {"jsonrpc": "2.0", "id": mid,
                "result": call_tool(params.get("name"), params.get("arguments") or {})}
    if mid is None:                     # notifications/initialized 之类
        return None
    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": "不支持的方法：%s" % method}}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        reply = handle(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
