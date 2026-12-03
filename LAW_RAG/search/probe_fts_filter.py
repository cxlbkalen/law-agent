# -*- coding: utf-8 -*-
"""
验证 FTS5 + UNINDEXED 元数据列的过滤语义（v2 提案的核心假设）。

要回答四件事：
  1. WHERE ... AND validity='有效'            能不能用
  2. AND category IN (...)                    能不能用
  3. LIMIT 是作用在过滤之后，还是之前
  4. 与 v1（FTS 取 N 条 → 回主库筛）相比，同等条件下能多拿回多少

用样本库跑，不动正式库。
"""
import os, sqlite3, time, sys

DB = sys.argv[1] if len(sys.argv) > 1 else (
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "LAW_database", "law_fts_test.db.building")))

QUERIES = ["合同", "赔偿", "离婚", "工伤", "借款", "侵权", "租赁", "遗嘱"]


def conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def count(c, sql, args=()):
    return c.execute(sql, args).fetchone()[0]


def main():
    if not os.path.exists(DB):
        print("找不到库：", DB); return
    c = conn()

    # ---------- 0. 库里到底有什么 ----------
    print("=" * 66)
    print("0. 样本库分布")
    print("=" * 66)
    n = count(c, "SELECT count(*) FROM chunks_fts")
    print(f"总行数 {n:,}")
    for col in ("validity", "category", "region"):
        rows = c.execute(
            f"SELECT {col}, count(*) c FROM chunks_fts GROUP BY 1 ORDER BY 2 DESC LIMIT 6"
        ).fetchall()
        print(f"  {col}: " + "  ".join(f"{r[0]}={r[1]}" for r in rows))

    # ---------- 1. 等值过滤可用性 ----------
    print()
    print("=" * 66)
    print("1. UNINDEXED 列等值过滤")
    print("=" * 66)
    try:
        v = c.execute(
            "SELECT count(*) FROM chunks_fts WHERE validity = ?", ("有效",)
        ).fetchone()[0]
        print(f"  validity='有效'           OK  {v:,} 行")
    except Exception as e:
        print("  validity 过滤失败：", e)

    try:
        v = c.execute(
            "SELECT count(*) FROM chunks_fts WHERE validity = '有效' AND category = '法律'"
        ).fetchone()[0]
        print(f"  + category='法律'         OK  {v:,} 行")
    except Exception as e:
        print("  category 过滤失败：", e)

    try:
        marks = ",".join("?" * 3)
        v = c.execute(
            f"SELECT count(*) FROM chunks_fts WHERE category IN ({marks})",
            ("法律", "行政法规", "司法解释"),
        ).fetchone()[0]
        print(f"  category IN (3 值)        OK  {v:,} 行")
    except Exception as e:
        print("  category IN 失败：", e)

    try:
        v = c.execute(
            "SELECT count(*) FROM chunks_fts WHERE title LIKE ?", ("%民法典%",)
        ).fetchone()[0]
        print(f"  title LIKE '%民法典%'     OK  {v:,} 行")
    except Exception as e:
        print("  title LIKE 失败：", e)

    # ---------- 2. MATCH + 过滤 组合 ----------
    print()
    print("=" * 66)
    print("2. MATCH 与过滤能否共存")
    print("=" * 66)
    q = "合同"
    try:
        v = c.execute(
            "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ? AND validity = '有效'",
            (q,),
        ).fetchone()[0]
        v0 = c.execute(
            "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (q,)
        ).fetchone()[0]
        print(f"  MATCH '{q}'              {v0:,} 行")
        print(f"  MATCH '{q}' + validity   {v:,} 行")
    except Exception as e:
        print("  组合失败：", e)

    # ---------- 3. LIMIT 语义：最关键的一条 ----------
    print()
    print("=" * 66)
    print("3. LIMIT 作用在过滤前还是后")
    print("=" * 66)
    print("   若 LIMIT 在过滤后 → 返回 400 条且全部合格")
    print("   若 LIMIT 在过滤前（v1 病）→ 返回值远小于 400")
    print()
    LIM = 400
    ok_all = True
    for term in QUERIES:
        # v2：条件下推，交给 SQL
        sql = ("SELECT chunk_id, validity, category FROM chunks_fts "
               "WHERE chunks_fts MATCH ? AND validity = ? AND category = ? LIMIT ?")
        try:
            rows = c.execute(sql, (term, "有效", "法律", LIM)).fetchall()
        except Exception as e:
            print(f"  {term}: 查询失败 {e}"); ok_all = False; continue
        got = len(rows)
        bad = sum(1 for r in rows if r["validity"] != "有效" or r["category"] != "法律")
        # 极端条件：库里基本没有的组合，检验是被截断还是被过滤
        tag = "满额" if got == LIM else f"仅 {got}/{LIM}"
        print(f"  {term:4s} 严条件(有效+法律) {got:>4}/{LIM}  {tag}  不合格 {bad}")
        if bad:
            ok_all = False

    # 极端条件：必然凑不满 400，看是否老实返回全部
    print()
    print("  极端条件（必然凑不满，检验是否被截断）：")
    for cat in ("监察法规", "指导性案例"):
        rows = c.execute(
            "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ? AND category = ?",
            (q, cat)).fetchone()[0]
        allrow = c.execute(
            "SELECT count(*) FROM chunks_fts WHERE category = ?", (cat,)).fetchone()[0]
        print(f"    category={cat:6s} 全库 {allrow:>5}  MATCH'{q}' 后 {rows:>4}")

    # ---------- 4. v1 vs v2 收率对比（用真实的国家法级档位条件） ----------
    print()
    print("=" * 66)
    print("4. v1 vs v2 — 名额浪费了多少")
    print("=" * 66)
    NATIONAL = ("宪法", "法律", "行政法规", "司法解释", "监察法规", "指导性案例")
    marks = ",".join("?" * len(NATIONAL))
    print("   条件 = validity='有效' AND category IN (宪法/法律/行政法规/司法解释/…)")
    print("   v1 = FTS 取 400 → Python 筛 ；v2 = SQL 直接筛 + LIMIT 400")
    print()
    print(f"   {'词':6s} {'v1 到手':>8s} {'v2 到手':>8s} {'提升':>8s}  {'v1 池内合格率':>12s}")
    tot1 = tot2 = 0
    for term in QUERIES:
        # v1：先取 400 条（不带过滤），再看里面有几条合格
        raw = c.execute(
            "SELECT validity, category FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT ?",
            (term, LIM)).fetchall()
        good = sum(1 for r in raw if r["validity"] == "有效" and r["category"] in NATIONAL)
        # v2
        v2 = len(c.execute(
            f"SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
            f"AND validity = ? AND category IN ({marks}) LIMIT ?",
            (term, "有效") + NATIONAL + (LIM,)).fetchall())
        tot1 += good; tot2 += v2
        rate = good / len(raw) * 100 if raw else 0
        gain = f"+{(v2 - good) / good * 100:.0f}%" if good else "n/a"
        print(f"   {term:6s} {good:>8} {v2:>8} {gain:>8}  {rate:>11.1f}%")
    g = f"+{(tot2 - tot1) / tot1 * 100:.0f}%" if tot1 else "n/a"
    print(f"   {'合计':6s} {tot1:>8} {tot2:>8} {g:>8}")

    # ---------- 5. 延迟 ----------
    print()
    print("=" * 66)
    print("5. 延迟（各跑 5 次取均值）")
    print("=" * 66)
    for label, sql, args in (
        ("MATCH only        ", "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT 400", (q,)),
        ("MATCH + 元数据过滤 ", "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
                              "AND validity='有效' AND category='法律' LIMIT 400", (q,)),
    ):
        t = time.time()
        for _ in range(5):
            c.execute(sql, args).fetchall()
        print(f"  {label} {(time.time() - t) / 5 * 1000:6.1f} ms")

    print()
    print("=" * 66)
    print("结论：", "LIMIT 确实作用在过滤之后，v2 假设成立" if ok_all
          else "存在不合格行，v2 假设需要修正")
    print("=" * 66)


if __name__ == "__main__":
    main()
