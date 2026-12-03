# -*- coding: utf-8 -*-
"""只测规则本身，不跑检索——快速验证误伤。

误拒比漏拒更伤：把"中国公民去美国要签证吗"这种**能用中国法答**的问题拒掉，
用户会觉得系统坏了。
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answerability import judge

# (问题, 入选法条正文摘要, 期望)
CASES = [
    # —— 应拒：问的是外国法程序，法条里也没有该国 ——
    ("如何申请美国旅游签证",
     "中国公民出境入境，应当依法申请办理护照或者其他旅行证件。", "refuse"),
    ("在美国注册公司需要什么材料",
     "设立公司，应当依法向公司登记机关申请设立登记。", "refuse"),
    ("日本离婚后财产怎么分割",
     "离婚时，夫妻的共同财产由双方协议处理。", "refuse"),

    # —— 不该拒：涉外但中国法能答 ——
    ("中国公民去美国旅游需要签证吗",
     "中国公民出境入境，应当依法申请办理护照或者其他旅行证件。", "ok/warn"),
    ("外国人在中国工作需要办什么手续",
     "外国人在中国境内工作，应当按照规定取得工作许可和工作类居留证件。", "ok/warn"),
    ("香港公司在深圳设立分公司要走什么程序",
     "香港特别行政区、澳门特别行政区投资者在内地投资，参照适用外商投资法。", "ok/warn"),
    ("台湾同胞在大陆投资有什么优惠",
     "台湾同胞在大陆投资，依照国家有关规定办理。", "ok/warn"),

    # —— 完全不涉及域外 ——
    ("离婚时不满两周岁的小孩归谁",
     "离婚后，不满两周岁的子女，以由母亲直接抚养为原则。", "ok"),
    ("买到假冒伪劣商品可以要求几倍赔偿",
     "经营者提供商品或者服务有欺诈行为的，增加赔偿的金额为三倍。", "ok"),
    ("公司没签书面劳动合同，员工可以主张什么",
     "用人单位自用工之日起超过一个月不满一年未订立书面劳动合同，"
     "应当向劳动者每月支付二倍的工资。", "ok"),

    # —— 边缘：外国名只是顺带提到 ——
    ("我在美国公司上班，被中国公司辞退了能要赔偿吗",
     "用人单位违法解除劳动合同，应当支付赔偿金。", "ok/warn"),
    ("中美贸易战对进口关税有什么影响",
     "进口货物的收货人应当依法缴纳关税。", "ok/warn"),
]


class FakeClause:
    def __init__(self, text):
        self.text = text


def main():
    print(f"{'问题':<34}{'期望':<10}{'实际':<10}判定理由")
    print("-" * 100)
    bad = []
    for q, body, expect in CASES:
        v = judge(q, [FakeClause(body)])
        actual = v.level
        ok = (actual in expect) if "/" in expect else (actual == expect)
        if not ok:
            bad.append((q, expect, actual, v.reason))
        print(f"{q[:32]:<34}{expect:<10}{actual:<10}{v.reason[:44]}")
    print()
    if bad:
        print(f"不符合预期 {len(bad)} 例：")
        for q, e, a, r in bad:
            print(f"  {q}\n    期望 {e}，实际 {a}：{r}")
    else:
        print(f"全部 {len(CASES)} 例符合预期")


if __name__ == "__main__":
    main()
