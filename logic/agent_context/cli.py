# -*- coding: utf-8 -*-
"""命令行入口：不接 UI 也能验证上下文层。

    cd logic
    python -m agent_context "公司拖欠工资三个月能仲裁吗"
    python -m agent_context "接着上面说" --session s1
    python -m agent_context --rag recall.txt "看看这个" --session s1
    python -m agent_context "问题" --dry-run            # 只看上下文，不调模型
    python -m agent_context "问题" --trace --messages    # 打印处理轨迹与消息
    python -m agent_context --stats --session s1
    python -m agent_context --summary --session s1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .graph import AgentContextLayer
from .types import TurnInput


def _print_output(out, show_trace: bool, show_messages: bool) -> None:
    print("=" * 78)
    print(f"轮次 {out.turn_id}｜{out.stats.brief()}")
    if out.flags:
        print("标记：" + "、".join(out.flags))
    print("-" * 78)
    print(out.answer if out.answer else "（无回答）")
    print("-" * 78)
    print(f"上下文：系统 {out.stats.system_chars} 字（hash {out.stats.system_hash}）"
          f"｜摘要 {out.stats.summary_chars} 字 / {out.stats.summary_segments} 段"
          f"｜窗口 {out.stats.window_turns} 轮 / 已压缩 {out.stats.summarized_turns} 轮"
          f"｜回放 {out.stats.replay_messages} 条消息（工具 {out.stats.replay_tool_calls} 次）"
          f"｜RAG {out.stats.rag_chars} 字" + ("（已截断）" if out.stats.rag_truncated else "")
          + f"｜本轮工具 {out.stats.tool_calls} 次 / {out.stats.tool_rounds} 轮")
    for r in out.tool_records:
        print(f"  · {r.name} {r.brief()} {r.arguments}")
    for e in out.raw.get("errors") or []:
        print("  ! " + e)
    if show_trace:
        print("-" * 78)
        for t in out.raw.get("trace") or []:
            print("  " + t)
    if show_messages:
        from .context import dump_messages
        print("-" * 78)
        print(dump_messages(out.messages))
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agent_context", description="Agent 上下文层")
    ap.add_argument("text", nargs="*", help="用户提问（应来自用户输入层处理后的文本）")
    ap.add_argument("--rag", "-r", default="", help="本轮 RAG 召回纯文本文件路径")
    ap.add_argument("--session", "-s", default="cli", help="会话 ID")
    ap.add_argument("--turn", default="", help="轮次 ID（默认自动生成）")
    ap.add_argument("--json", action="store_true", help="输出完整 TurnOutput JSON")
    ap.add_argument("--trace", action="store_true", help="打印处理轨迹")
    ap.add_argument("--messages", action="store_true", help="打印发给模型的完整消息")
    ap.add_argument("--dry-run", action="store_true", help="只组装上下文，不调用模型")
    ap.add_argument("--stats", action="store_true", help="打印记忆/工具/配置状态后退出")
    ap.add_argument("--summary", action="store_true", help="打印当前会话的滚动摘要")
    args = ap.parse_args(argv)

    layer = AgentContextLayer()
    if args.stats:
        print(json.dumps(layer.stats(args.session), ensure_ascii=False, indent=2))
        return 0
    if args.summary:
        store = layer.deps.store
        segs = layer.summaries(args.session)
        print(json.dumps({
            "summary": layer.summary(args.session),
            "segments": [{**s, "turn_ids": store.summary_turn_ids(s.get("summary_id") or "")}
                         for s in segs],
        }, ensure_ascii=False, indent=2))
        return 0

    text = " ".join(args.text).strip()
    rag = ""
    if args.rag:
        p = Path(args.rag)
        if not p.exists():
            ap.error(f"找不到召回文件：{p}")
        rag = p.read_text(encoding="utf-8", errors="replace")

    if not text and not rag:
        ap.error("请提供提问文字或 --rag 召回文件")

    turn = TurnInput(question=text, rag_text=rag, session_id=args.session,
                     turn_id=args.turn)

    if args.dry_run:
        built = layer.build_context(turn)
        from .context import dump_messages
        print("=" * 78)
        print(f"上下文（dry-run）：{built.stats.brief()}")
        print(f"系统提示词 {built.stats.system_chars} 字，hash {built.stats.system_hash}")
        if built.flags:
            print("标记：" + "、".join(built.flags))
        print("-" * 78)
        print(dump_messages(built.messages))
        return 0

    out = layer.run(turn)
    if args.json:
        print(json.dumps(out.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_output(out, show_trace=args.trace, show_messages=args.messages)
    return 0 if out.answer else 1


if __name__ == "__main__":
    sys.exit(main())
