# -*- coding: utf-8 -*-
"""为「检索前是否需要地区信息」定判据：统计候选领域词在地方法规/国家法里的分布。

判据思路：一个事项如果**只在地方法规里被规范**（国家法几乎不提），那用户不给地区就
答不准；反之国家法本身能兜住（如离婚抚养、继承顺序、定金罚则），就不该追问。

看两个量：
  n_loc —— 标题含该词的地方法规部数（绝对量，太少说明不是高频事项）
  ratio —— 地方法规占比（越高说明越依赖地方规定）
"""
import sqlite3
from collections import Counter

import os
DB = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "LAW_database", "law.db"))

CAND = {
    "A 疑似地方专属": ["市容", "环境卫生", "城市管理", "物业管理", "电梯", "燃气", "供热",
                 "供水", "停车", "养犬", "烟花爆竹", "垃圾分类", "绿化", "户外广告",
                 "违法建设", "房屋租赁", "维修资金", "物业服务", "住宅"],
    "B 全国统一": ["抚养", "继承", "遗嘱", "定金", "违约金", "离婚", "结婚", "收养",
                 "抵押权", "买卖合同", "借款合同", "保证合同", "诉讼时效", "代理"],
    "C 执行标准": ["工伤", "最低工资", "住房公积金", "社会保险", "医疗保险",
                 "消费者权益", "道路交通", "交通事故", "未成年人保护", "环境保护",
                 "大气污染", "水污染", "噪声", "食品安全", "安全生产", "消防",
                 "土地管理", "房屋拆迁", "征收"],
}

def main():
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT title, category FROM documents").fetchall()
    print(f"documents 总数 {len(rows)}")
    print()

    def cnt(w, loc):
        n = 0
        for title, cat in rows:
            if w in (title or ""):
                if (cat == "地方法规") == loc:
                    n += 1
        return n

    print("=" * 82)
    print(f"{'领域词':<14}{'地方':>7}{'国家':>7}{'地方占比':>10}{'倍数':>8}  判定")
    print("-" * 82)
    for grp, words in CAND.items():
        print(f"--- {grp}")
        for w in words:
            nl = cnt(w, True)
            nn = cnt(w, False)
            tot = nl + nn
            ratio = nl / tot if tot else 0
            mult = (nl / nn) if nn else (999 if nl else 0)
            if nl >= 30 and ratio >= 0.90:
                flag = "★ 需地区"
            elif nl >= 15 and ratio >= 0.75:
                flag = "△ 可问"
            else:
                flag = "否"
            print(f"{w:<14}{nl:>7}{nn:>7}{ratio:>9.0%}{mult:>8.1f}  {flag}")
        print()

if __name__ == "__main__":
    main()
