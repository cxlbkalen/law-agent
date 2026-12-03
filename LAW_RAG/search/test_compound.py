# -*- coding: utf-8 -*-
"""复合问题拆解单测——专盯"不该拆的拆了"。

误拆的代价不只是多跑一次召回：池子名额被劈成两半，本来对的那半可能被挤出去。
所以判定收得很紧，宁可漏拆（保持现状：只答一半），不可多拆（两半都变差）。
"""
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compound import split

# (问题, 期望拆出的事实段；空列表 = 不拆)
CASES = [
    # —— 应拆：两个疑问焦点 ——
    ("离婚时房子怎么分，孩子归谁", ["离婚时房子怎么分", "孩子归谁"]),
    # —— 应拆：强连接词连接两个事实 ——
    ("公司拖欠工资还把我辞退了，能要什么", None),      # 只查不拆成 1 段
    ("买的房子漏水又有质量问题，能退吗", None),
    # —— 不该拆：先陈情后发问，只有一个诉求 ——
    ("劳动合同到期公司不续签，需要支付经济补偿吗", []),
    ("我和公司签了竞业协议，现在离职了公司不给补偿怎么办", []),
    ("老板不发工资怎么办", []),
    ("离婚时不满两周岁的小孩归谁", []),
    ("买到假冒伪劣商品可以要求几倍赔偿", []),
    ("小区电梯广告的收益归谁", []),
    ("借车出事故怎么赔", []),
    ("上班途中被车撞了算不算工伤", []),
    ("物业费不交会被起诉吗", []),
    ("公司没签书面劳动合同，员工可以主张什么", []),
    ("试用期被辞退有赔偿吗", []),
]


def main():
    print(f"{'问题':<44}{'段数':<6}拆出的事实段")
    print("-" * 100)
    bad = []
    for q, expect in CASES:
        got = split(q)
        ok = True if expect is None else (got == expect)
        if not ok:
            bad.append((q, expect, got))
        print(f"{q[:42]:<44}{len(got):<6}{got}")
    print()
    if bad:
        print(f"不符合预期 {len(bad)} 例：")
        for q, e, g in bad:
            print(f"  {q}\n    期望 {e}，实际 {g}")
    else:
        print(f"全部 {len(CASES)} 例符合预期")


if __name__ == "__main__":
    main()
