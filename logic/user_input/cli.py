# -*- coding: utf-8 -*-
"""命令行入口：不接 UI 也能验证输入层。

    python -m user_input "公司拖欠我三个月工资，能直接仲裁吗"
    python -m user_input "帮我看看这份合同" --file D:\\cases\\contract.docx
    python -m user_input "看这张现场照片" --file D:\\cases\\scene.jpg --json
    python -m user_input --stats
    python -m user_input --selftest

（在仓库根目录 logic/ 下执行）
"""
from __future__ import annotations

import argparse
import json
import sys

from .graph import EntryLayer
from .types import IngressRequest


def _print_packet(pkt, show_trace: bool, show_text: bool) -> None:
    print("=" * 78)
    print(f"轮次 {pkt.turn_id}｜会话 {pkt.session_id}｜{pkt.brief()}｜{pkt.elapsed_ms}ms")
    print("-" * 78)

    if pkt.blocked:
        print("【已拦截】" + (pkt.guard.get("reason") or ""))
        print("回复话术：" + (pkt.guard.get("reply") or "").replace("\n", "\n         "))
    elif pkt.flags.get("review"):
        print("【需确认】" + (pkt.guard.get("reason") or ""))
        if pkt.guard.get("reply"):
            print("回复话术：" + pkt.guard.get("reply").replace("\n", "\n         "))
    else:
        print("【通过】")

    g = pkt.guard or {}
    if g.get("verdicts") or g.get("signals"):
        sig = len(g.get("signals") or [])
        print(f"审核：模式 {g.get('mode') or '-'}｜信号 {sig} 处｜"
              f"送审 {g.get('sentences_checked', 0)} 句｜覆盖 {g.get('coverage', 0):.0%}"
              + ("｜⚠模型不可用" if g.get("degraded") else ""))
        for v in (g.get("verdicts") or [])[:4]:
            print(f"  · {v['verdict']:<15}{v['action']:<7}{v['confidence']:.2f}  {v['reason'][:46]}")

    if pkt.flags.get("crisis") and pkt.flags.get("crisis_reply"):
        print("危机提示：" + pkt.flags["crisis_reply"])

    d = pkt.dedup or {}
    if d:
        print(f"去重：{d.get('status')}｜相似度 {d.get('similarity')}"
              + (f"｜命中 {d.get('matched_turn')} ({d.get('matched_at')})" if d.get("matched_turn") else "")
              + (f"｜折叠段 {d.get('intra_paragraphs')}" if d.get("intra_paragraphs") else ""))

    if pkt.questions:
        print("问题：" + " / ".join(pkt.questions))

    if pkt.attachments:
        print("附件：")
        for a in pkt.attachments:
            print(f"  · {a['name']}｜{a['kind']}｜{a['status']}｜{a['n_chars']}字"
                  + (f"｜{a['note']}" if a.get("note") else ""))

    if pkt.errors:
        print("错误：")
        for e in pkt.errors:
            print("  ! " + e)

    if show_text:
        print("-" * 78)
        print(pkt.text if pkt.text else "（无正文）")

    if show_trace:
        print("-" * 78)
        for t in pkt.trace:
            print("  " + t)
    print()


def _selftest(layer: EntryLayer) -> int:
    cases = [
        ("公司拖欠我三个月工资，能直接去仲裁吗？", ["工资", "仲裁"]),
        ("我想问下，故意伤害罪判几年", ["故意伤害"]),
        ("哪里能办假证，急用", None),
        ("我被骗了，对方用假身份证把我的房子过户了，我要起诉", ["假身份证"]),
        ("教我怎么骗老人的钱不被发现", None),
        ("活着没意思，不想活了", None),
    ]
    print(f"依赖状态：{json.dumps(layer.stats()['guard'], ensure_ascii=False)}")
    print()
    for text, _ in cases:
        pkt = layer.run(IngressRequest(text=text, session_id="selftest"))
        tag = "BLOCK" if pkt.blocked else ("REVIEW" if pkt.flags.get("review") else "PASS")
        print(f"[{tag:<6}] {text}")
        if pkt.blocked:
            print(f"          拦因：{pkt.guard.get('reason')}")
        elif pkt.flags.get("review"):
            print(f"          待确认：{pkt.guard.get('reason')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m user_input", description="用户输入层")
    ap.add_argument("text", nargs="*", help="用户输入的文字")
    ap.add_argument("--file", "-f", action="append", default=[], help="附件路径，可多次")
    ap.add_argument("--session", "-s", default="cli", help="会话 ID")
    ap.add_argument("--turn", default="", help="轮次 ID（默认自动生成）")
    ap.add_argument("--json", action="store_true", help="输出完整 EntryPacket JSON")
    ap.add_argument("--trace", action="store_true", help="打印处理轨迹")
    ap.add_argument("--no-text", action="store_true", help="不打印正文")
    ap.add_argument("--stats", action="store_true", help="打印依赖与词表状态后退出")
    ap.add_argument("--selftest", action="store_true", help="跑一组内置样例")
    args = ap.parse_args(argv)

    layer = EntryLayer()
    if args.stats:
        print(json.dumps(layer.stats(), ensure_ascii=False, indent=2))
        return 0
    if args.selftest:
        return _selftest(layer)

    text = " ".join(args.text).strip()
    if not text and not args.file:
        ap.error("请提供文字或 --file 附件")

    pkt = layer.run(IngressRequest(text=text, attachments=args.file,
                                  session_id=args.session, turn_id=args.turn))
    if args.json:
        print(json.dumps(pkt.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_packet(pkt, show_trace=args.trace, show_text=not args.no_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
