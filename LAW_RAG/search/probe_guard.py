# -*- coding: utf-8 -*-
"""可答性判定的端到端验收：判定接到链路上之后，材料到底变成什么样。

只看 `judge()` 的返回值不够——真正要验的是：**拒答时模型拿到的 prompt 里有没有法条正文**。
所以这里直接跑 `context_for()`，检查 pack.text 里是否还残留 `[1] 《XX》第X条` 这种条目。

四组：
  域外（应拒）      必须是 refuse，且 prompt 里不能出现任何条文正文
  语料无答案（不拒）这组**不该**被域外规则拦下（"股票开户"的真问题是语料覆盖不足，
                    不是管辖错位；硬按域外拒会掩盖真正的召回问题）
  涉外但可答（不拒）拒了就是误伤，这是最不能接受的错
  正常可答（对照）  必须完全不受影响

用法:
  python probe_guard.py
  python probe_guard.py --show "如何申请美国旅游签证"   # 看完整 prompt
"""
import argparse
import re
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from context import context_for          # noqa: E402

FOREIGN = [
    "如何申请美国旅游签证",
    "在美国注册公司需要什么材料",
    "日本离婚后财产怎么分割",
    "德国公司法对股东有哪些义务",
]
GAP = [
    "股票开户需要什么条件",
    "律师执业证怎么考",
    "公司注册需要多少注册资本",
]
FOREIGN_OK = [
    "外国人在中国工作需要办什么手续",
    "中国公民去美国旅游需要签证吗",
    "香港公司在深圳设立分公司要走什么程序",
]
NORMAL = [
    "离婚时不满两周岁的小孩归谁",
    "买到假冒伪劣商品可以要求几倍赔偿",
    "公司没签书面劳动合同，员工可以主张什么",
]

# prompt 里出现这个就说明法条正文还在
ARTICLE_LINE = re.compile(r"^\[\d+\] 《")


def run(q, **kw):
    pack = context_for(q, **kw)
    lvl = pack.verdict.level if pack.verdict is not None else "none"
    n_art = sum(1 for ln in pack.text.splitlines() if ARTICLE_LINE.match(ln))
    return pack, lvl, n_art


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", help="打印这个问题命中的完整 prompt")
    args = ap.parse_args()

    if args.show:
        pack, lvl, _ = run(args.show)
        print(f"问题：{args.show}")
        print(f"判定：{lvl}  {pack.verdict.reason if pack.verdict else ''}")
        print(f"命中条数 {len(pack.clauses)}，上下文 {pack.n_chars} 字")
        print("=" * 78)
        print(pack.text)
        return

    groups = [
        ("域外（应拒）", FOREIGN, ("refuse",)),
        ("语料无答案（不该拒）", GAP, ("ok", "warn")),
        ("涉外但可答（拒了就是误伤）", FOREIGN_OK, ("ok", "warn")),
        ("正常可答（对照）", NORMAL, ("ok",)),
    ]

    print(f"{'问题':<32}{'判定':<9}{'条文条目':>8}  说明")
    print("-" * 104)
    fails = []
    for name, qs, allowed in groups:
        print(f"\n【{name}】")
        for q in qs:
            pack, lvl, n_art = run(q)
            leak = (lvl == "refuse" and n_art > 0)
            ok = (lvl in allowed) and not leak
            if not ok:
                fails.append((q, lvl, n_art, allowed))
            note = ""
            if lvl == "refuse":
                note = "法条正文已移除" if n_art == 0 else f"!! 仍残留 {n_art} 条正文"
            elif pack.verdict is not None and pack.verdict.reason:
                note = pack.verdict.reason[:34]
            print(f"  {q[:30]:<32}{lvl:<9}{n_art:>8}  {note}{'' if ok else '   << 不符预期'}")

    print()
    if fails:
        print(f"不符预期 {len(fails)} 例：")
        for q, lvl, n, allowed in fails:
            print(f"  {q}  判定 {lvl}（期望 {'/'.join(allowed)}），条文 {n} 条")
    else:
        print(f"全部 {sum(len(g[1]) for g in groups)} 例通过")


if __name__ == "__main__":
    main()
