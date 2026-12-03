# -*- coding: utf-8 -*-
"""交互式对话入口：双击 `开始对话.bat` 启动，或命令行 `python chat.py`。

与 `python -m orchestration "问题"` 的区别：这里保持一个会话 ID，
多轮对话会带着历史进上下文层，适合真正"聊天"而不是单次提问。

命令：
    /help      帮助
    /new       开一个新会话（清空历史上下文）
    /stats     查看依赖状态
    /trace     显示/隐藏本轮流程轨迹
    /quit      退出（也可 Ctrl+C / Ctrl+D）

离线零成本演示：`python chat.py --demo`（假模型 + 假检索，不花 API 费用）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid

# Windows 控制台中文：bat 里已 chcp 65001，这里再兜一层
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HELP = """可用命令：
  /help     显示本帮助
  /new      开新会话（旧上下文不再带入）
  /stats    查看检索/模型依赖状态
  /trace    切换是否显示流程轨迹
  /quit     退出

直接输入问题即可。一轮 40–110 秒（看任务数与是否辩论），首次要加载约 45 万条索引。
"""


def _fmt_num(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n or 0)


def _round_summary(out, elapsed_s: float) -> str:
    """一行统计：token 取全链路 trace，拿不到就退回任务统计并注明。"""
    bits = [f"耗时 {elapsed_s:.1f}s"]
    from lca_core import trace as T
    tr = T.trace_of(getattr(out, "trace_id", "") or "")
    if tr is not None:
        s = tr.summary()
        llm = s.get("llm") or {}
        rag = s.get("retrieval") or {}
        bits.append(f"模型调用 {int(llm.get('calls') or 0)} 次")
        bits.append(f"token {_fmt_num(llm.get('prompt_tokens', 0) + llm.get('completion_tokens', 0))}"
                    f"（推理 {_fmt_num(llm.get('reasoning_tokens', 0))}）")
        if int(rag.get("calls") or 0):
            bits.append(f"检索 {int(rag['calls'])} 次")
    else:
        bits.append(f"任务 token {_fmt_num(getattr(out.stats, 'tokens_used', 0))}（仅任务）")
    try:
        bits.append(out.stats.brief())
    except Exception:      # noqa: BLE001  统计不能影响答复
        pass
    return "｜".join(bits)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="法律咨询 Agent 交互式对话")
    ap.add_argument("--demo", action="store_true",
                    help="离线演示：假模型 + 假检索，零成本、秒回")
    ap.add_argument("--session", default="", help="指定会话 ID（默认自动生成）")
    args = ap.parse_args(argv)

    if args.demo:
        from orchestration.demo import demo_deps
        agent = LegalAgent(deps=demo_deps(debate=True))
        print("【离线演示模式】假模型 + 假检索，不调 API、不花钱。")
    else:
        from lca_core.config import build_settings
        settings = build_settings()
        if not settings.chat.usable:
            print("没有找到可用的模型配置。请检查 logic/.env 里的 OPENAI_API_KEY / BASE_URL。")
            print("也可以先用离线演示：python chat.py --demo")
            return 2
        print("正在初始化：加载检索索引（首次约 10–20 秒）……", flush=True)
        t0 = time.perf_counter()
        agent = LegalAgent(settings=settings)
        print(f"就绪（{time.perf_counter() - t0:.1f}s）。输入 /help 看命令，直接输入问题开始。\n",
              flush=True)

    session = args.session.strip() or ("chat-" + uuid.uuid4().hex[:8])
    show_trace = False
    print(f"会话：{session}")
    print("─" * 74, flush=True)

    while True:
        try:
            text = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not text:
            continue
        if text.startswith("/"):
            cmd = text.lower().split()[0]
            if cmd in ("/quit", "/exit", "/q"):
                print("再见。")
                return 0
            if cmd == "/help":
                print(HELP)
                continue
            if cmd == "/new":
                session = "chat-" + uuid.uuid4().hex[:8]
                print(f"已开新会话：{session}（旧上下文不再带入）")
                continue
            if cmd == "/stats":
                print(json.dumps(agent.stats(), ensure_ascii=False, indent=2))
                continue
            if cmd == "/trace":
                show_trace = not show_trace
                print(f"流程轨迹：{'开' if show_trace else '关'}")
                continue
            print(f"未知命令 {text}。输入 /help 查看可用命令。")
            continue

        if not args.demo:
            print("思考中……（一轮通常 40–110 秒，请勿重复发送）", flush=True)
        t0 = time.perf_counter()
        try:
            out = agent.run(text, session_id=session)
        except KeyboardInterrupt:
            print("\n已中断本轮。上一条问题没有完成，可以重新提问。")
            continue
        except Exception as exc:      # noqa: BLE001  交互入口不能因为一轮失败就退出
            print(f"\n本轮出错：{type(exc).__name__}: {exc}")
            print("如果是模型/网络问题，稍后再试；输入 /stats 看依赖状态。")
            continue
        elapsed = time.perf_counter() - t0

        print("\n" + "─" * 74)
        print("助手> " + (out.answer or "（本轮没有产出答复）"))
        print("─" * 74)
        print(_round_summary(out, elapsed))
        if out.flags:
            print("标记：" + "、".join(out.flags))
        if out.unfinished:
            print("未完成：" + ", ".join(t.id for t in out.unfinished))
        if show_trace:
            for line in out.trace or []:
                print("  " + line)
        print(flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
