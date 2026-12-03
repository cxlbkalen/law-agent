# -*- coding: utf-8 -*-
"""bge-reranker-large vs base：同一批 query/候选，比延迟与分数一致性。"""
import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, split_articles, MODEL as LARGE

BASE = r"C:/Users/CXLBK/.cache/huggingface/hub/models--BAAI--bge-reranker-base/snapshots/2cfc18c9415c912f9d8155881c133215df768a70"
Q = "离婚时不满两周岁的子女抚养权归谁"

def build_pairs():
    s = HybridSearcher()
    _, cands, _, _ = s.search(Q, top=40, filters=Filters())
    rk = Reranker()
    pairs = []
    for r in cands:
        segs = split_articles(r.get("text") or "")
        if not segs:
            pairs.append([Q, rk.build_passage(r)]); continue
        for seg in segs:
            pairs.append([Q, rk.build_passage(r, seg)])
    return pairs

def main():
    sys.stdout.reconfigure(line_buffering=True)
    pairs = build_pairs()
    print(f"同一批 {len(pairs)} 对 (query, 条文)\n")
    outs = {}
    for name, path in (("large", LARGE), ("base", BASE)):
        rk = Reranker(model_path=path)
        t0 = time.perf_counter(); rk.score("预热", []); load = time.perf_counter()-t0
        m = rk.model
        m.predict(pairs, batch_size=8, show_progress_bar=False)
        t0 = time.perf_counter()
        sc = m.predict(pairs, batch_size=8, show_progress_bar=False)
        dt = time.perf_counter()-t0
        outs[name] = np.array(sc)
        print(f"{name:<6} 加载 {load:.1f}s  推理 {dt:6.2f}s  "
              f"{len(pairs)/dt:.1f} 对/秒   分数均值 {sc.mean():.3f} 最大 {sc.max():.3f}")
    a, b = outs["large"], outs["base"]
    la, lb = list(np.argsort(-a)[:5]), list(np.argsort(-b)[:5])
    print(f"\n分数相关系数 {np.corrcoef(a, b)[0,1]:.3f}")
    print(f"前5候选下标  large={la}")
    print(f"             base ={lb}")
    print(f"前5一致={la == lb}")

if __name__ == "__main__":
    main()
