# -*- coding: utf-8 -*-
"""命令行：跑整条链路。

    cd logic
    python -m orchestration "公司拖欠我三个月工资，能仲裁吗"
    python -m orchestration "同一句" --session u1 --trace
    python -m orchestration "同一句" --plan-only          # 只看规划，不执行不调生成
    python -m orchestration "同一句" --demo                # 离线演示，不花 API
    python -m orchestration --stats
"""
from __future__ import annotations

import argparse
import json
import sys

from .graph import LegalAgent
from .types import STATUS_DONE
from lca_core.config import build_settings


def _print_output(out, *, show_trace: bool, show_plan: bool) -> None:
    print("=" * 78)
    print(f"轮次 {out.turn_id or '-'}｜会话 {out.session_id}｜{out.brief()}")
    if out.trace_id:
        print(f"trace {out.trace_id}（python -m lca_core tree {out.trace_id}）")
    if out.flags:
        print("标记：" + "、".join(out.flags))
    print("-" * 78)
    print(out.answer or "（无回答）")
    print("-" * 78)

    if show_plan:
        print("任务清单：")
        for t in out.plan:
            mark = {"done": "✅", "failed": "❌", "skipped": "⏭", "pending": "…"}.get(
                t.status, "?")
            rag = "检索" if t.needs_rag else "不检索"
            print(f"  {mark} {t.id}｜{t.goal}｜{rag}"
                  + (f"｜尝试 {t.attempts} 次" if t.attempts else ""))
        if out.unfinished:
            print(f"  未完成：{', '.join(t.id for t in out.unfinished)}")

    print(f"统计：{out.stats.brief()}")
    if out.debate is not None:
        print(f"对抗审查：{out.debate.brief()}")
        d = out.debate
        if d.adjudication and d.adjudication.disputed_points:
            for i, p in enumerate(d.adjudication.disputed_points, 1):
                print(f"  {i}. 〔{p.severity}〕{p.description}"
                      f"｜依据 {','.join(p.cited_hit_ids) or '无'}")
        if d.degraded:
            print(f"  ! 未完成完整对抗校验：{d.degrade_reason}")
    for r in out.results:
        print(f"  · {r.task_id} {len(r.answer)}字 {r.elapsed_ms}ms"
              f"｜检索 {r.rag_hits} 条" + ("（不可用）" if r.rag_degraded else "")
              + ("（跳过）" if r.rag_skipped else "")
              + (f"｜{r.error}" if r.error else ""))
    for e in out.errors:
        print("  ! " + e)

    if show_trace:
        print("-" * 78)
        for line in out.trace:
            print(line)
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orchestration",
                                 description="法律咨询 Agent（plan-and-execute）")
    ap.add_argument("text", nargs="*", help="用户输入（原始文本，会先过输入层）")
    ap.add_argument("--session", "-s", default="cli", help="会话 ID")
    ap.add_argument("--turn", default="", help="轮次 ID")
    ap.add_argument("--json", action="store_true", help="输出完整 FlowOutput JSON")
    ap.add_argument("--trace", action="store_true", help="打印全流程轨迹")
    ap.add_argument("--plan-only", action="store_true", help="只跑到规划，不执行")
    ap.add_argument("--no-plan", action="store_true", help="不打印任务清单")
    ap.add_argument("--demo", action="store_true", help="离线演示（假模型，不调 API）")
    ap.add_argument("--debate", action="store_true",
                    help="演示/运行时启用对抗辩论（--demo 时用争议评估类计划）")
    ap.add_argument("--no-debate", action="store_true", help="关闭对抗辩论分支")
    ap.add_argument("--rounds", type=int, default=0, help="重试轮数上限（默认 3）")
    ap.add_argument("--trace-tree", action="store_true",
                    help="跑完打印整棵调用树（span 层级 + 每步耗时与 token）")
    ap.add_argument("--stats", action="store_true", help="打印依赖状态后退出")
    args = ap.parse_args(argv)

    if args.demo:
        from .demo import demo_deps
        agent = LegalAgent(deps=demo_deps(debate=args.debate,
                                         max_rounds=args.rounds or None))
    else:
        settings = build_settings()
        if args.no_debate:
            settings.debate_enabled = False
        agent = LegalAgent(settings=settings, max_rounds=args.rounds or None)

    if args.stats:
        print(json.dumps(agent.stats(), ensure_ascii=False, indent=2))
        return 0

    text = " ".join(args.text).strip()
    if not text:
        ap.error("请提供用户输入")

    if args.plan_only:
        data = agent.preview_plan(text, session_id=args.session)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    out = agent.run(text, session_id=args.session, turn_id=args.turn)
    if args.json:
        print(json.dumps(out.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_output(out, show_trace=args.trace, show_plan=not args.no_plan)

    if args.trace_tree:
        from lca_core import trace as T
        tr = T.trace_of(out.trace_id)
        if tr is None:
            print("本轮没有可用的 trace（LCA_TRACE=0 或已被清理）")
        else:
            print("-" * 78)
            print(tr.tree())
            s = tr.summary()
            tok, rag_s = s["llm"], s["retrieval"]
            rag_bits = [f"检索 {rag_s['calls']} 次"]
            if rag_s["cached"]:
                rag_bits.append(f"复用 {rag_s['cached']}")
            if rag_s["skipped"]:
                rag_bits.append(f"不需要 {rag_s['skipped']}")
            if rag_s["degraded"]:
                rag_bits.append(f"降级 {rag_s['degraded']}")
            print("-" * 78)
            print(f"汇总：模型 {tok['calls']} 次／prompt {tok['prompt_tokens']} tok／"
                  f"completion {tok['completion_tokens']} tok"
                  + (f"（推理 {tok['reasoning_tokens']}）" if tok["reasoning_tokens"] else "")
                  + (f"（--demo 假模型，不计 token）"
                     if args.demo and not tok["calls"] else "")
                  + "｜" + "·".join(rag_bits) + f"/命中 {rag_s['hits']} 条"
                  + f"｜事件 {s['events']} 条")
            if s["cost"]:
                print(f"成本估算：{s['cost']['total']} {s['cost']['currency']}")
            if s["errors"]:
                for e in s["errors"][:5]:
                    print(f"! {e}")
            if tr.saved_path:
                print(f"已落盘：{tr.saved_path}")
    return 0 if out.ok else 1


if __name__ == "__main__":
    sys.exit(main())
