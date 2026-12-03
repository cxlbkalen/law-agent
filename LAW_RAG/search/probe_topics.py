# -*- coding: utf-8 -*-
"""查为什么有些查询抽不出 topics（BM25 那一路会因此整条空掉）。"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from query_rewrite import Rewriter

r = Rewriter()
print("KEEP_POS =", sorted(r.KEEP_POS))
print("pseg 可用:", r._pseg is not None)
print()

CASES = ["合同违约", "合同违约怎么办", "违约金怎么算", "欠钱不还", "离婚",
         "房租不退", "合同违约赔偿", "公司不给加班费", "借钱不还怎么办",
         "邻居噪音扰民", "网购退货", "被狗咬伤谁负责"]

for q in CASES:
    norm = r.normalize(q)
    seg = list(r._pseg.cut(norm)) if r._pseg else list(r._jieba.cut(norm))
    tagged = "  ".join(f"{w}/{f}" for w, f in seg)
    p = r.rewrite(q)
    mark = "  ← 空" if not p.topics else ""
    print(f"{q:<14} {p.topics}{mark}")
    print(f"   切词: {tagged}")
    print(f"   形态: {p.shape}")
