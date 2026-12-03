# -*- coding: utf-8 -*-
"""看法律术语词典里收了哪些"动词/形容词"词性的词——这些词最具判别力，
却被 KEEP_POS 白名单挡在门外。"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from query_rewrite import Rewriter

r = Rewriter()
print("_known 词数:", len(r._known))
print("_known 样例:", list(r._known)[:20])
print()

WORDS = ["违约", "离婚", "侵权", "受贿", "诈骗", "抄袭", "殴打", "遗弃", "虐待",
         "逃逸", "拖欠", "退款", "退货", "解除", "撤销", "继承", "抚养", "赡养",
         "工伤", "赔偿", "欠薪", "加班", "打赏", "泄露", "诽谤", "侮辱", "盗窃",
         "抢劫", "醉驾", "吸毒", "重婚", "家暴"]

print(f"{'词':<8}{'在词典':>7}{'pseg词性':>10}{'stopwords':>10}")
for w in WORDS:
    tag = next((f for t, f in r._pseg.cut(w)), "-")
    in_known = w in r._known
    in_stop = w in r.stopwords
    print(f"{w:<8}{'是' if in_known else '':>7}{tag:>10}{'是' if in_stop else '':>10}")

print("\nstopwords 里的动词/常用词样例:", [w for w in list(r.stopwords)[:40]])
