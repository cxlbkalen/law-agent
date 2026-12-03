# -*- coding: utf-8 -*-
"""重排提速：int8 动态量化 vs fp32（直接走 transformers，绕开 CrossEncoder 封装）。

基准结论（probe_rerank_batch.py）：
  · 批量推理本来就有（predict(pairs, batch_size=8)），不是逐条循环
  · batch 加大反而更慢：8→17.5s，16→20.8s，32→27.9s，64→39.7s
  · 长度排序、max_length 无效（库内部已排序，平均长度仅 99 token）
瓶颈是 fp32 算力本身，所以测 int8。硬要求：Top5 名次不能变。
"""
import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from hybrid_search import HybridSearcher, Filters
from rerank import Reranker, split_articles, MODEL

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
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    print(f"{len(pairs)} 对 (query, 条文)")

    batch = tok([p[0] for p in pairs], [p[1] for p in pairs],
                padding=True, truncation=True, max_length=512, return_tensors="pt")

    def run(model, bs, warm=False):
        outs = []
        with torch.inference_mode():
            for i in range(0, batch["input_ids"].shape[0], bs):
                b = {k: v[i:i + bs] for k, v in batch.items()}
                outs.append(model(**b).logits.squeeze(-1))
        return torch.cat(outs).numpy()

    # 预热
    run(mdl, 8)
    t0 = time.perf_counter(); a = run(mdl, 8); t_fp32 = time.perf_counter() - t0
    print(f"fp32 batch=8   {t_fp32:6.2f}s")

    t0 = time.perf_counter()
    q = torch.quantization.quantize_dynamic(mdl, {torch.nn.Linear}, dtype=torch.qint8)
    print(f"量化耗时       {time.perf_counter()-t0:6.2f}s")

    sq = torch.sigmoid(torch.tensor(a)).numpy()
    for bs in (8, 16, 32):
        run(q, bs)
        t0 = time.perf_counter(); b = run(q, bs); dt = time.perf_counter() - t0
        d = np.abs(a - b)
        top_a = list(np.argsort(-a)[:5]); top_b = list(np.argsort(-b)[:5])
        print(f"int8 batch={bs:<3} {dt:6.2f}s  {t_fp32/dt:>4.1f}x  最大差 {d.max():.4f}  "
              f"平均差 {d.mean():.4f}  Top5 相同={top_a == top_b}")

if __name__ == "__main__":
    main()
