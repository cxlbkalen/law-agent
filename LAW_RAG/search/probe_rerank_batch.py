# -*- coding: utf-8 -*-
"""重排延迟到底花在哪：批大小、最大长度、padding 浪费、线程数。

先确认一件事：rerank.py 已经是 model.predict(pairs, batch_size=...)，不是逐条循环。
所以优化空间不在"要不要批量"，而在 batch_size 太小 / 序列被 padding 到 512 /
一对一对长度差很多的样本混在一个 batch 里。

测四组：
  A 不同 batch_size
  B 按长度排序后再分批（少 padding）
  C 不同 max_length
  D 线程数
"""
import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, split_articles, MODEL

QUERY = "离婚时不满两周岁的子女抚养权归谁"


def build_pairs():
    s = HybridSearcher()
    _, cands, _, _ = s.search(QUERY, top=40, filters=Filters())
    rk = Reranker()
    pairs, owner = [], []
    for i, r in enumerate(cands):
        segs = split_articles(r.get("text") or "")
        if not segs:
            pairs.append([QUERY, rk.build_passage(r)]); owner.append(i); continue
        for seg in segs:
            pairs.append([QUERY, rk.build_passage(r, seg)]); owner.append(i)
    return pairs


def tok_stats(rk, pairs):
    tok = rk.model.tokenizer
    lens = [len(tok(p[0], p[1], truncation=True, max_length=512)["input_ids"]) for p in pairs]
    return len(lens), sum(lens), max(lens), sum(lens) / len(lens)


def run(rk, pairs, bs, sort_by_len=False, ml=512, threads=None):
    if threads:
        torch.set_num_threads(threads)
    ps = sorted(pairs, key=lambda p: len(p[1])) if sort_by_len else pairs
    rk.model.max_length = ml
    t0 = time.perf_counter()
    out = rk.model.predict(ps, batch_size=bs, show_progress_bar=False)
    dt = time.perf_counter() - t0
    return dt, out


def main():
    pairs = build_pairs()
    rk = Reranker()
    rk.score("预热", [])           # 触发加载
    n, total, mx, avg = tok_stats(rk, pairs)
    print(f"候选条数 40 → 展开 {n} 个 (query, 条文) 对")
    print(f"token 总 {total:,}  平均 {avg:.0f}  最长 {mx}")
    print(f"padding 浪费（相对按 512 计）：{1 - total / (n * 512):.0%}")
    print(f"torch 线程 {torch.get_num_threads()}，CPU 核 {os.cpu_count()}\n")

    print(f"{'配置':<34}{'秒':>8}{'相对':>8}{'分/秒':>9}")
    print("-" * 60)
    base = None
    rows = []
    for bs in (8, 16, 32, 64):
        dt, _ = run(rk, pairs, bs)
        base = base or dt
        rows.append((f"batch={bs:<3} 512 原序", dt))
    for bs in (8, 16, 32, 64):
        dt, _ = run(rk, pairs, bs, sort_by_len=True)
        rows.append((f"batch={bs:<3} 512 长度排序", dt))
    for ml in (256, 320):
        for bs in (32, 64):
            dt, _ = run(rk, pairs, bs, sort_by_len=True, ml=ml)
            rows.append((f"batch={bs:<3} {ml} 长度排序", dt))
    for th in (4, 8, 16):
        dt, _ = run(rk, pairs, 32, sort_by_len=True, ml=256, threads=th)
        rows.append((f"batch=32  256 排序 线程{th}", dt))
    for name, dt in rows:
        print(f"{name:<34}{dt:>8.2f}{base/dt:>7.1f}x{n/dt:>9.1f}")

if __name__ == "__main__":
    main()
