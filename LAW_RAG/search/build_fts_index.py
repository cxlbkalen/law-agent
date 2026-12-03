# -*- coding: utf-8 -*-
"""在独立数据库里建 FTS5 全文索引，供 BM25 关键词召回使用。

为什么单独一个库：
  law.db 正被 embed.py 持续写入（WAL 允许一写多读，但不允许两个写者），
  索引若也写 law.db 会频繁 database is locked。FTS 是纯派生数据，
  拆到 law_fts.db 后读写互不干扰，重建也不影响主库。

为什么要存元数据列（v1 → v2）
----------------------------
v1 只存 chunk_id + 切分文本，于是元数据过滤只能"取 400 条候选 → 回主库筛"。
这在严条件下是错的：`LIMIT 400` 发生在过滤之前，400 条里可能只有 5 条合格，
剩下 29 个名额的命中被白白丢掉。
v2 把 validity / category / region / title / publish_date 作为 UNINDEXED 列存进索引，
过滤条件可以直接写进 SQL：

    WHERE chunks_fts MATCH ? AND validity='有效' AND category IN (...) LIMIT 400

这样 `LIMIT` 作用在**过滤之后**，倒排侧才真正做到了前置过滤。UNINDEXED 表示这些列
不参与倒排、不花检索时间，只是随行存储，代价约 60MB。

注意 FTS5 的语义：MATCH 仍然先定位候选集，再按这些列筛，所以极端宽泛的检索词
会比 v1 慢一点（多一次行过滤）；换来的候选不再被 LIMIT 截断，召回是对的。

索引内容是从 chunks.text 经 jieba 切分后的空格串（tokenize=unicode61），
不用 trigram 的原因：trigram 对 2 字词（"彩礼""工伤"）完全失效，
而法律查询里 2-3 字术语占比很高。

用法:
  python build_fts_index.py                # 全量重建（写临时库，成功后原子替换）
  python build_fts_index.py --limit 5000   # 小样本验证
  python build_fts_index.py --stats        # 只看索引状态
"""
import argparse
import os
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import textseg  # noqa: E402

DB = os.path.normpath(os.path.join(HERE, "..", "LAW_database", "law.db"))
FTS_DB = os.path.normpath(os.path.join(HERE, "..", "LAW_database", "law_fts.db"))
BATCH = 5000
SCHEMA_VERSION = 2

DDL = """
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    chunk_id UNINDEXED,
    seg,
    validity UNINDEXED,
    category UNINDEXED,
    region UNINDEXED,
    title UNINDEXED,
    publish_date UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
)
"""


def schema_version(con):
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(chunks_fts)")]
    except sqlite3.OperationalError:
        return 0
    if not cols:
        return 0
    return 2 if "validity" in cols else 1


def stats(con, dst_path=None):
    dst = con
    dst_path = dst_path or FTS_DB
    try:
        n = dst.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    except sqlite3.OperationalError:
        print("chunks_fts 不存在，尚未建索引")
        return
    size = os.path.getsize(dst_path) / 1024 / 1024 if os.path.exists(dst_path) else 0
    print(f"chunks_fts 行数 {n:,}   schema v{schema_version(dst)}   "
          f"{os.path.basename(dst_path)} {size:,.0f} MB")
    try:
        r = dst.execute("SELECT chunk_id, validity, category, title FROM chunks_fts LIMIT 1").fetchone()
        print(f"  样例 {r[0]}｜{r[1]}｜{r[2]}｜{r[3][:24]}")
    except sqlite3.OperationalError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 片，用于验证")
    ap.add_argument("--stride", type=int, default=0,
                    help="每隔 N 片取 1 片做分层抽样（配合 --limit，用于验证）")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--target", default=FTS_DB, help="输出库路径（默认正式库）")
    args = ap.parse_args()

    if args.stats:
        con = sqlite3.connect(f"file:{args.target}?mode=ro", uri=True)
        stats(con, args.target)
        con.close()
        return

    # 先写临时库，建完再整体替换，避免中途失败留下半成品
    final = args.target
    tmp = final + ".building"
    for p in (tmp, tmp + "-wal", tmp + "-shm"):
        if os.path.exists(p):
            os.remove(p)

    dst = sqlite3.connect(tmp)
    dst.execute("PRAGMA journal_mode=WAL")
    dst.execute("PRAGMA synchronous=NORMAL")

    src = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)

    t0 = time.time()
    textseg.init()
    print(f"词典加载完成 {time.time() - t0:.1f}s", flush=True)

    total = src.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if args.limit:
        total = min(total, args.limit)

    dst.execute("DROP TABLE IF EXISTS chunks_fts")
    dst.execute(DDL)
    dst.commit()

    # 元数据随行带入：一次 JOIN 拿全，避免逐片回查 documents
    if args.stride and args.stride > 1:
        # 分层抽样：跨全库每 N 片取 1 片，保证 category / validity / region 都有分布
        # （只按 rowid 取前 N 片会全落在同一篇法规里，验证过滤语义时会得出假结论）
        cur = src.execute(f"""
            SELECT chunk_id, text, validity, category, region, title, publish_date
            FROM (
                SELECT c.chunk_id, c.text, d.validity, d.category, d.region,
                       d.title, d.publish_date,
                       ROW_NUMBER() OVER (ORDER BY c.rowid) AS rn
                FROM chunks c JOIN documents d USING (doc_id)
            ) WHERE rn % {int(args.stride)} = 1
            LIMIT {total}""")
    else:
        cur = src.execute(f"""
            SELECT c.chunk_id, c.text, d.validity, d.category, d.region,
                   d.title, d.publish_date
            FROM chunks c JOIN documents d USING (doc_id)
            ORDER BY c.rowid LIMIT {total}""")
    done = 0
    t0 = time.time()
    while True:
        rows = cur.fetchmany(BATCH)
        if not rows:
            break
        payload = [(r[0], textseg.seg(r[1]), r[2], r[3], r[4], r[5], r[6])
                   for r in rows]
        dst.executemany(
            "INSERT INTO chunks_fts (chunk_id, seg, validity, category, region, "
            "title, publish_date) VALUES (?, ?, ?, ?, ?, ?, ?)", payload)
        dst.commit()
        done += len(rows)
        el = time.time() - t0
        rate = done / el if el else 0
        eta = (total - done) / rate if rate else 0
        print(f"  {done:,}/{total:,}  {done / total * 100:5.1f}%  "
              f"{rate:,.0f} 片/秒  剩余 {eta / 60:.1f} 分钟", flush=True)

    print("优化索引 …", flush=True)
    dst.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
    dst.commit()
    dst.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    dst.close()
    src.close()

    if args.limit:
        print(f"样本库留在 {tmp}（未替换正式库）")
    else:
        os.replace(tmp, final)
        for p in (final + "-wal", final + "-shm"):
            if os.path.exists(p):
                os.remove(p)
        print(f"已原子替换 {final}")
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟")

    con = sqlite3.connect(f"file:{final if not args.limit else tmp}?mode=ro", uri=True)
    stats(con, final if not args.limit else tmp)
    con.close()


if __name__ == "__main__":
    main()
