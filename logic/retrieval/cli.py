# -*- coding: utf-8 -*-
"""命令行：验证检索层。

    cd logic
    python -m retrieval "公司拖欠工资三个月能仲裁吗"
    python -m retrieval "劳动合同到期不续签" --top 8 --text
    python -m retrieval --stats
"""
from __future__ import annotations

import argparse
import json
import sys

from .retriever import build_retriever


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m retrieval", description="法律检索层")
    ap.add_argument("query", nargs="*", help="检索问题")
    ap.add_argument("--top", type=int, default=0, help="返回条数（默认取配置）")
    ap.add_argument("--text", action="store_true", help="直接打印给模型看的召回文本")
    ap.add_argument("--json", action="store_true", help="打印完整 RetrievalResult")
    ap.add_argument("--stats", action="store_true", help="打印引擎状态后退出")
    args = ap.parse_args(argv)

    r = build_retriever()
    if args.stats:
        print(json.dumps(r.stats(), ensure_ascii=False, indent=2))
        return 0

    q = " ".join(args.query).strip()
    if not q:
        ap.error("请提供检索问题")

    res = r.search(q, top=args.top or None)
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"查询：{res.query}")
    print(f"状态：{res.brief()}" + (f"｜过滤 {res.filters}" if res.filters else ""))
    if res.degraded:
        print(f"降级原因：{res.reason}")
        return 1
    if args.text:
        print("-" * 78)
        print(res.to_text() or "（无召回）")
        return 0
    for i, h in enumerate(res.hits, 1):
        flag = " [条号命中]" if h.article_hit else ""
        print(f"\n{i}. [{h.score:.4f}] {h.cite}{flag}")
        print(f"   {h.meta_line()}｜{'/'.join(h.routes) or '-'}")
        body = h.text.replace("\n", " ")
        print(f"   {body[:180]}{'…' if len(body) > 180 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
