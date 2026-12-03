# -*- coding: utf-8 -*-
"""在"公平路径"（predict 内部按长度排序）上精调 batch 与线程数。

上一轮 probe_rerank_batch.py 的结论是 batch 越大越慢、8 最快；这里把 4–12 之间
扫细一点，并试 24 线程（CPU 24 核，当前只用了 16）。
"""
import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, split_articles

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
    rk = Reranker(); rk.score("预热", [])
    m = rk.model
    print(f"{len(pairs)} 对，线程 {torch.get_num_threads()}")

    best = (1e9, None)
    for th in (16, 24):
        torch.set_num_threads(th)
        for bs in (4, 6, 8, 10, 12, 16):
            m.predict(pairs, batch_size=bs, show_progress_bar=False)   # 预热
            t0 = time.perf_counter()
            m.predict(pairs, batch_size=bs, show_progress_bar=False)
            dt = time.perf_counter() - t0
            if dt < best[0]:
                best = (dt, (th, bs))
            print(f"线程{th:<3} batch={bs:<3}{dt:7.2f}s")
    print(f"\n最优 线程{best[1][0]} batch={best[1][1]}  {best[0]:.2f}s")


if __name__ == "__main__":
    main()
