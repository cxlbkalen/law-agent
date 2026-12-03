# -*- coding: utf-8 -*-
"""全库上快速核对下推是否真生效：
  1. 下推后的返回结果是否 100% 合格（回主库逐条验）
  2. 两种走法的延迟
  3. 严条件下 v1 会不会交不满 k
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import HybridSearcher, Filters, FTS_DB   # noqa: E402


def main():
    s = HybridSearcher()
    print("schema v2:", s._fts_meta_ok(), "|", FTS_DB, os.path.getsize(FTS_DB) // 2**20, "MB")

    # 逐条回主库验证元数据是否真的合格
    def verify(ids, f):
        if not ids:
            return 0, 0
        con = s._con()
        ph = ",".join("?" * len(ids))
        good = con.execute(f"""
            SELECT COUNT(*) FROM chunks c JOIN documents d USING (doc_id)
            WHERE c.chunk_id IN ({ph}) AND d.validity = ?
        """, [*ids, f.validity]).fetchone()[0]
        con.close()
        return good, len(ids)

    cases = [
        ("合同违约", Filters()),
        ("工伤赔偿", Filters()),
        ("宁波 电梯 广告收益", Filters(regions=["宁波"])),
        ("个人信息泄露", Filters(categories=["法律"])),
    ]

    print()
    print(f"{'查询':<22}{'走法':<8}{'返回':>5}{'合格':>5}{'ms':>8}")
    print("─" * 50)
    for q, f in cases:
        plan = s.rewriter.rewrite(q)
        for mode in (False, True):
            s.use_fts_pushdown = mode
            t = time.perf_counter()
            hits = s.bm25_recall(plan.topics, f, k=30)
            dt = (time.perf_counter() - t) * 1000
            ids = [c for c, _ in hits]
            good, tot = verify(ids, f)
            print(f"{q[:20]:<22}{'v2' if mode else 'v1':<8}{tot:>5}{good:>5}{dt:>8.0f}")
        print()

    # 延迟：空条件 vs 严条件，各 5 次
    print("延迟（5 次均值）")
    plan = s.rewriter.rewrite("合同违约赔偿")
    for label, f in (("无条件        ", Filters()),
                     ("仅有效        ", Filters()),
                     ("有效+法律     ", Filters(categories=["法律"])),
                     ("有效+法律+浙江", Filters(categories=["法律"], regions=["浙江"]))):
        for mode in (False, True):
            s.use_fts_pushdown = mode
            s.bm25_recall(plan.topics, f, k=30)   # 预热
            t = time.perf_counter()
            for _ in range(5):
                s.bm25_recall(plan.topics, f, k=30)
            dt = (time.perf_counter() - t) / 5 * 1000
            print(f"  {label} {'v2' if mode else 'v1'}  {dt:6.1f} ms")


if __name__ == "__main__":
    main()
