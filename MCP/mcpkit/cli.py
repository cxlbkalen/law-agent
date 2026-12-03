"""通用命令行：任何 MCP 服务，只要写一份 JSON 配置就能调。

    python -m mcpkit servers                  # 列出配置里的服务
    python -m mcpkit ping                     # 握手 + 列工具（不耗业务配额）
    python -m mcpkit tools                    # 详细列工具与参数
    python -m mcpkit call search_judgments '{"q":"竞业限制","pageSize":3}'
    python -m mcpkit text search_judgments '{"q":"竞业限制","pageSize":3}'
    python -m mcpkit schema                   # 输出 OpenAI function-calling 用的 schema

配置默认找 ./examples/wenshucha.json，可用 --config 指定，或 -c 直接内联 JSON。
"""

import argparse
import json
import os
import sys

from .client import MCPHub, load_config
from .errors import MCPError
from .tools import describe_tools, load_tool_specs

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "examples", "wenshucha.json")


def _hub(args):
    if args.inline:
        return MCPHub(load_config(inline=json.loads(args.inline)))
    path = args.config or os.environ.get("MCP_CONFIG") or DEFAULT_CONFIG
    if not os.path.exists(path):
        raise SystemExit("找不到配置文件：%s（用 --config 指定）" % path)
    return MCPHub(load_config(path=path))


def cmd_servers(hub, _a):
    for name, client in hub.clients.items():
        cfg = client.config
        where = cfg.url if cfg.transport == "http" else "%s %s" % (cfg.command, " ".join(cfg.args))
        print("%-12s %-6s %s" % (name, cfg.transport, where))
        if cfg.headers:
            print("             headers: %s" % ", ".join(cfg.headers))


def cmd_ping(hub, a):
    client = hub.client(a.server)
    info = client.connect()
    tools = client.list_tools()
    print("服务    ：%s" % client.config.name)
    print("服务端  ：%s" % (info or "(未返回 serverInfo)"))
    print("协议版本：%s" % client.protocol_version)
    print("工具数  ：%d" % len(tools))
    print("工具    ：%s" % ", ".join(t.get("name", "?") for t in tools))


def _target(hub, a):
    """指定了 --server 就只针对那一家，否则针对整份配置。"""
    return hub.client(a.server) if getattr(a, "server", None) else hub


def cmd_tools(hub, a):
    specs = load_tool_specs(_target(hub, a), only=a.only, exclude=a.exclude)
    if a.json:
        print(json.dumps([{"server": s.server, "name": s.name, "llm_name": s.llm_name(),
                           "description": s.description, "input_schema": s.input_schema} for s in specs],
                         ensure_ascii=False, indent=2))
        return
    print(describe_tools(specs, header="共 %d 个工具" % len(specs)))


def cmd_schema(hub, a):
    specs = load_tool_specs(_target(hub, a), only=a.only, exclude=a.exclude)
    print(json.dumps([s.to_function_schema() for s in specs], ensure_ascii=False, indent=2))


def _parse_args(raw):
    if not raw:
        return {}
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(
            "参数不是合法 JSON：%s\n"
            "提示：整段用双引号包住，内部的键值引号写成 \\\" ；或先把参数存成文件再传路径" % e
        ) from e
    if not isinstance(val, dict):
        raise SystemExit("参数必须是 JSON 对象")
    return val


def cmd_call(hub, a, *, text_mode):
    args = _parse_args(a.arguments)
    client = hub.client(a.server)
    if text_mode:
        out = client.call_text(a.tool, args, max_chars=a.max_chars)
    else:
        out = client.call(a.tool, args)
        out = json.dumps(out, ensure_ascii=False, indent=2)
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            f.write(out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, indent=2))
        print("已写入：%s（%d 字符）" % (os.path.abspath(a.save), len(out)))
        return
    print(out)


def _add_globals(p, *, suppress=False):
    """给主命令或子命令挂全局参数。

    子命令用 default=SUPPRESS：没显式给出就不写这一项，
    从而不会把主命令已经解析到的值覆盖成 None（argparse 的 parents 会覆盖，别用）。
    """
    d = argparse.SUPPRESS if suppress else None
    p.add_argument("--config", default=d, metavar="PATH",
                   help="配置文件路径，默认 examples/wenshucha.json")
    p.add_argument("-c", "--inline", default=d, metavar="JSON",
                   help="直接给 JSON 配置（与 --config 二选一）")
    p.add_argument("--server", default=d, metavar="NAME", help="多服务配置时指定服务名")
    p.add_argument("-v", "--verbose", dest="verbose", action="store_true",
                   default=argparse.SUPPRESS if suppress else False, help="打印 HTTP 细节")
    p.add_argument("--json", dest="json", action="store_true",
                   default=argparse.SUPPRESS if suppress else False, help="输出原始 JSON")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="mcpkit", description="通用 MCP 客户端命令行",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：python -m mcpkit tools\n"
               "    python -m mcpkit call search_judgments \"{\\\"q\\\":\\\"违约金\\\",\\\"pageSize\\\":1}\" --json\n"
               "    python -m mcpkit --config examples/multi_server.json ping --server localdemo",
    )
    _add_globals(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, help_text, extra in (
        ("servers", "列出配置中的服务", None),
        ("ping", "握手并列出工具名（不耗业务配额）", None),
        ("tools", "列工具与参数详情", "filter"),
        ("schema", "输出 function-calling schema", "filter"),
        ("call", "调用工具（返回 JSON）", "call"),
        ("text", "调用工具（返回压缩文本）", "call"),
    ):
        p = sub.add_parser(name, help=help_text)
        _add_globals(p, suppress=True)
        if extra == "filter":
            p.add_argument("--only", nargs="*", help="只看这些工具")
            p.add_argument("--exclude", nargs="*", help="排除这些工具")
        elif extra == "call":
            p.add_argument("tool")
            p.add_argument("arguments", nargs="?", help="JSON 对象字符串")
            p.add_argument("--max-chars", dest="max_chars", type=int, help="结果截断长度")
            p.add_argument("--save", help="把结果写入文件")

    a = ap.parse_args(argv)
    hub = _hub(a)
    if a.verbose:
        for client in hub.clients.values():
            client.config.debug = True
    try:
        if a.cmd == "servers":
            cmd_servers(hub, a)
        elif a.cmd == "ping":
            cmd_ping(hub, a)
        elif a.cmd == "tools":
            cmd_tools(hub, a)
        elif a.cmd == "schema":
            cmd_schema(hub, a)
        elif a.cmd == "call":
            cmd_call(hub, a, text_mode=False)
        elif a.cmd == "text":
            cmd_call(hub, a, text_mode=True)
    except MCPError as e:
        hub.close()
        sys.exit("✖ [%s] %s" % (e.code, e))
    finally:
        hub.close()


if __name__ == "__main__":
    main()
