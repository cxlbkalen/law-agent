# -*- coding: utf-8 -*-
"""把 Chroma 里的向量导成一份 .npy，供内存暴力检索用。

为什么需要这一步
----------------
45 万条 × 512 维的全库余弦计算只要 30ms（实测 27.5ms 矩阵乘 + 2.8ms 取 Top50），
真正慢的是"从 Chroma 把向量读出来"——按 id 分批取 30 万条要 9.5 秒。所以把向量一次性
落到一个连续的 .npy 里，之后用 mmap 打开、交给 BLAS 算，检索就从"秒级 + 近似"变成
"毫秒级 + 精确"。

产物（放在库目录下）：
  vecs.fp32.npy    形状 (N, 512)，行主序，与 ids.json 逐行对应
  vecs.ids.json    ["L00001-c001", ...]，顺序即 npy 的行号

这两个文件是纯派生物，删掉随时可以从 Chroma 重新导出。

用法:
  python export_vectors.py              # 导出（约 75 秒）
  python export_vectors.py --fp16       # 存 fp16，体积减半（464MB）
  python export_vectors.py --force      # 已存在也重导
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.normpath(os.path.join(HERE, "..", "LAW_database"))
NPY = os.path.join(DB_DIR, "vecs.fp32.npy")
IDS = os.path.join(DB_DIR, "vecs.ids.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default=DB_DIR)
    ap.add_argument("--batch", type=int, default=10000)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    npy = os.path.join(args.db_dir, "vecs.fp16.npy" if args.fp16 else "vecs.fp32.npy")
    idf = os.path.join(args.db_dir, "vecs.ids.json")
    if os.path.exists(npy) and os.path.exists(idf) and not args.force:
        print(f"[skip] 已存在 {npy}（{os.path.getsize(npy) / 1e6:.0f}MB），--force 可重导")
        return

    import chromadb
    from chromadb.config import Settings
    col = chromadb.PersistentClient(
        path=args.db_dir, settings=Settings(anonymized_telemetry=False)
    ).get_collection("law")
    total = col.count()
    print(f"[export] Chroma {total:,} 条 → {npy}")

    t0 = time.time()
    all_ids, chunks = [], []
    offset = 0
    while offset < total:
        g = col.get(limit=args.batch, offset=offset, include=["embeddings"])
        if not g["ids"]:
            break
        all_ids.extend(g["ids"])
        chunks.append(np.asarray(g["embeddings"], dtype=np.float32))
        offset += len(g["ids"])
        if offset % (args.batch * 5) == 0 or offset >= total:
            print(f"  {offset:,}/{total:,}  {offset / (time.time() - t0):,.0f} 条/s", flush=True)

    M = np.vstack(chunks)
    if args.fp16:
        M = M.astype(np.float16)
    np.save(npy, M)
    json.dump(all_ids, open(idf, "w", encoding="utf-8"))
    print(f"[done] {M.shape} {M.dtype} → {os.path.getsize(npy) / 1e6:.0f}MB，"
          f"用时 {time.time() - t0:.0f}s")
    norms = np.linalg.norm(M[:200].astype(np.float32), axis=1)
    print(f"[check] 前 200 条 L2 范数 min={norms.min():.4f} max={norms.max():.4f}"
          f"（应≈1，否则点积不等于余弦）")


if __name__ == "__main__":
    main()
