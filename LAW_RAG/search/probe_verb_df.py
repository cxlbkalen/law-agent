# -*- coding: utf-8 -*-
"""决定能不能放开动词词性：如果通用动词在语料里 df 很高，bm25_recall 的
df<0.10 闸门会自动滤掉它们，那放开 'v' 就没有噪声风险。"""
import sys
import sqlite3
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_search import FTS_DB   # noqa

c = sqlite3.connect(f"file:{FTS_DB}?mode=ro", uri=True)
tot = c.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]


def df(w):
    n = c.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                  (f'"{w}"',)).fetchone()[0]
    return n / tot


GENERIC = ["承担", "作出", "进行", "要求", "主张", "认为", "表示", "提出", "给予",
           "属于", "需要", "可以", "应该", "处理", "解决", "负责", "认定", "存在",
           "发生", "造成", "导致", "产生", "提供", "使用", "签订", "履行", "支付",
           "返还", "退还", "收到", "购买", "出售", "参加", "知道", "同意", "拒绝",
           "帮助", "保护", "管理", "执行", "申请", "起诉", "判决", "规定", "依照"]
LEGAL_V = ["违约", "离婚", "受贿", "诈骗", "抄袭", "殴打", "遗弃", "虐待", "逃逸",
           "拖欠", "退款", "继承", "抚养", "赡养", "欠薪", "加班", "打赏", "泄露",
           "盗窃", "抢劫", "醉驾", "吸毒", "重婚", "租住", "解雇", "辞退", "辞工"]

print(f"{'通用动词':<10}{'df':>8}    |  {'法律动词':<10}{'df':>8}")
print("-" * 46)
for i in range(max(len(GENERIC), len(LEGAL_V))):
    left = right = ""
    if i < len(GENERIC):
        w = GENERIC[i]
        d = df(w)
        left = f"{w:<10}{d:>8.4f}{'  闸门拦住' if d >= 0.10 else ''}"
    if i < len(LEGAL_V):
        w = LEGAL_V[i]
        d = df(w)
        right = f"{w:<10}{d:>8.4f}{'  闸门拦住' if d >= 0.10 else ''}"
    print(f"{left:<34} |  {right}")

print()
g_pass = [w for w in GENERIC if df(w) < 0.10]
l_pass = [w for w in LEGAL_V if df(w) < 0.10]
print(f"通用动词能过 df<0.10 闸门的：{len(g_pass)}/{len(GENERIC)} → {g_pass}")
print(f"法律动词能过 df<0.10 闸门的：{len(l_pass)}/{len(LEGAL_V)}")
