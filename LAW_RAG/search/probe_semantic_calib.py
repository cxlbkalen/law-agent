# -*- coding: utf-8 -*-
"""标定语义兜底层的阈值。关键看两类：
  P 规则抓不到但**应该**追问的（语义层的价值所在）
  N 规则正确判 none 的**不能**被语义层翻案（误追问的代价）
"""
import sys
from region_need import score_topics, judge, _model

P = [
    ("楼下跳广场舞太吵了，能报警吗", "required/optional"),
    ("装修电钻声吵到邻居被投诉", "required/optional"),
    ("老房子加装电梯一楼不同意", "required"),
    ("公司食堂吃出钢丝球怎么赔", "optional"),
    ("外卖骑手逆行撞了人算谁的", "—"),
    ("饭店排烟管对着我家窗户", "required"),
    ("小区物业把绿地改成车位卖了", "required"),
    ("农民工工资被拖欠找谁", "required/optional"),
    ("我想在楼顶装个太阳能板要不要批", "required"),
    ("高考移民查得严吗", "—"),
]

N = [
    ("被邻居家的狗咬伤，主人要不要赔", "none"),
    ("离婚后对方不给抚养费怎么办", "none"),
    ("公司裁员不给经济补偿", "none"),
    ("借条没写利息还能要利息吗", "none"),
    ("网上下载电影被起诉侵权", "none"),
    ("离职后公司要求两年内不能去同行", "none"),
    ("楼上扔东西砸伤人但查不出是谁", "none"),
    ("老人去世没留遗嘱，房子怎么分", "none"),
    ("买到假冒伪劣商品可以要求几倍赔偿", "none"),
    ("小区电梯广告的收益归谁", "none"),
]

def main():
    _model()
    print(f"{'':2}{'问题':<32}{'top1':<11}{'分':>6}{'gap':>7}  top2/top3")
    print("=" * 96)
    for tag, rows in (("P", P), ("N", N)):
        print(f"--- {tag} 组")
        for q, want in rows:
            pairs = score_topics(q, topn=3)
            (s1, t1), (s2, t2), (s3, t3) = pairs
            r = judge(q)
            mark = "!" if tag == "N" and s1 >= 0.52 else " "
            print(f"{mark:2}{q:<32}{t1['name']:<11}{s1:>6.3f}{s1-s2:>7.3f}  "
                  f"{t2['name']}({s2:.2f}) {t3['name']}({s3:.2f})   [规则:{r.need}]")
        print()

if __name__ == "__main__":
    main()
