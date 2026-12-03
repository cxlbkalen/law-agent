# -*- coding: utf-8 -*-
"""复合问题端到端验收：走完整链路（改写→召回→重排→方面补充→拼上下文）。

只看 probe 里的真值命中不够，要看**最终 prompt**：
  1. 有没有〔问题分解〕块（告诉模型这题有两半）
  2. 缺的那半有没有被方面补充捞回来（header 带〔针对「...」〕）
  3. 单点问题**不能**出现〔问题分解〕（误拆会平白多一次打分）

对照组用 18 题里的三题，验证单点问题完全不受影响。

用法:
  python probe_compound.py
  python probe_compound.py --show "离婚时房子怎么分，孩子归谁"
"""
import argparse
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from context import context_for                       # noqa: E402
from eval_chain import hit                            # noqa: E402

# (问题, [(方面, 真值)])
COMPOUND = [
    ("离婚时房子怎么分，孩子归谁",
     [("房子", [{"law": "民法典", "arts": [1087]}]),
      ("孩子", [{"law": "民法典", "arts": [1084]}])]),
    ("公司拖欠工资还把我辞退了，能要什么",
     [("工资", [{"law": "劳动合同法", "arts": [30, 85]}]),
      ("辞退", [{"law": "劳动合同法", "arts": [87]}])]),
    # 真值修正：这一题的实际答案在城市房地产开发经营管理条例（主体结构不合格可退房）
    # 与商品房买卖合同解释（质量问题可解除、可要求修复）里，不在民法典。
    # 之前按民法典条号标真值，把它误判成"只答一半"——又一次尺子比结果更不可信。
    ("买的房子漏水又有质量问题，能退吗",
     [("质量", [{"law": "商品房买卖合同"}]),
      ("退房", [{"law": "城市房地产开发经营管理条例"},
                {"law": "商品房买卖合同"}])]),
]

CONTROL = [
    "离婚时不满两周岁的子女抚养权归谁",
    "公司没签书面劳动合同，员工可以主张什么",
    "小区电梯广告的收益归谁",
]


def _covers(c, truth):
    """Clause 本身就有 law 和条号，不必绕道 hit()（它要在正文里重新解析条号）。"""
    for t in truth:
        if t["law"] not in c.law:
            continue
        arts = t.get("arts") or []
        if not arts or c.no in arts:
            return True
    return False


def check(pack, halves):
    tags, got = [], []
    for name, truth in halves:
        ok = any(_covers(c, truth) for c in pack.clauses)
        got.append(ok)
        tags.append(f"{'有' if ok else '缺'} {name}")
    return got, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", help="打印这个问题的完整 prompt")
    args = ap.parse_args()

    if args.show:
        pack = context_for(args.show)
        print(f"问题：{args.show}")
        print(f"方面：{pack.aspects}   上下文 {len(pack.clauses)} 条 / {pack.n_chars} 字")
        print("=" * 78)
        print(pack.text)
        return

    print(f"{'问题':<34}{'条数':>4}{'分解块':>7}{'补充条':>6}  覆盖")
    print("-" * 96)
    bad = []
    tot = n = 0
    for q, halves in COMPOUND:
        pack = context_for(q)
        got, tags = check(pack, halves)
        extra = [c for c in pack.clauses if c.aspect]
        tot += sum(got)
        n += len(halves)
        ok = bool(pack.aspects)
        if not ok:
            bad.append(q)
        print(f"  {q[:32]:<34}{len(pack.clauses):>4}{'有' if ok else '无':>8}"
              f"{len(extra):>7}  {' '.join(tags)}")
        for c in extra:
            print(f"      补充：〔{c.aspect}〕《{c.law[:22]}》{c.label}  {c.score:.4f}")

    print(f"\n  复合题覆盖 {tot}/{n} 半")

    print("\n  对照组（单点问题，不该出现分解块与补充条）：")
    for q in CONTROL:
        pack = context_for(q)
        wrong = bool(pack.aspects) or any(c.aspect for c in pack.clauses)
        if wrong:
            bad.append(q)
        print(f"  {q[:32]:<34}{len(pack.clauses):>4}"
              f"{'有' if pack.aspects else '无':>8}"
              f"{len([c for c in pack.clauses if c.aspect]):>7}"
              f"  {'!! 不该触发' if wrong else 'ok'}")

    print()
    if bad:
        print(f"不符合预期 {len(bad)} 例：" + "；".join(bad))
    else:
        print("全部符合预期")


if __name__ == "__main__":
    main()
