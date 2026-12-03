# -*- coding: utf-8 -*-
"""地区判断单测 + 30 题回归。

回归期望很激进：30 题**全部**不应追问。
理由：这 30 题问的都是"规则"（归谁/算不算/能不能/什么责任），
民法典与国家法在全国适用一致，追问地区是纯打扰。
"""
import json, sys
from region_need import judge

# (问题, 期望档位)
CASES = [
    # ---- 用户给的两个标尺
    ("我骑电动车没带头盔扣多少钱", "required"),
    ("公司违反合同法不履行合同要承担什么责任", "none"),

    # ---- 地方专属，必须问
    ("小区供暖温度只有14度，能退费吗", "required"),
    ("我们这儿养狗要办证吗，一户能养几只", "required"),
    ("垃圾没分类被罚了，合理吗", "required"),
    ("楼下烧烤店油烟熏得开不了窗，怎么投诉", "required"),
    ("路边摆摊卖水果被城管扣了东西", "required"),
    ("买了车位还要交停车费吗", "required"),
    ("物业费一平米收三块五合理吗", "required"),
    ("小区门口树被物业砍了，谁批的", "required"),
    ("小区里放鞭炮被罚，罚多少", "required"),
    ("群租房被查，房东要担什么责任", "required"),
    ("公积金能贷多少钱", "required"),
    ("产假能休多少天", "required"),
    ("拆迁补偿标准是多少", "required"),

    # ---- 同事项，问数额才升级
    ("工伤十级伤残能赔多少钱", "required"),
    ("员工在上班途中被车撞了算不算工伤", "none"),
    ("交通事故死亡赔偿金怎么算", "required"),
    ("机动车闯红灯撞伤行人，赔偿责任怎么划分", "none"),

    # ---- 地方条例多但答案全国统一，不能问
    ("买到假冒伪劣商品可以要求几倍赔偿", "none"),
    ("小区电梯广告的收益归谁", "none"),
    ("未成年人打赏主播能要回来吗", "none"),

    # ---- 措辞不含表里的词、但确实属地方事（靠 cue 覆盖，不靠语义层）
    ("楼下跳广场舞太吵了，能报警吗", "optional"),
    ("装修电钻声吵到邻居被投诉", "optional"),
    ("老房子加装电梯一楼不同意", "required"),
    ("公司食堂吃出钢丝球怎么赔", "optional"),

    # ---- 语义层的陷阱题：语义极像"养犬管理"，实际是《民法典》第1245条
    ("被邻居家的狗咬伤，主人要不要赔", "none"),

    # ---- 民法典体系内，坚决不问
    ("离婚时不满两周岁的子女抚养权归谁", "none"),
    ("老人去世没留遗嘱，房子怎么分", "none"),
    ("交了定金对方违约，能要求双倍返还吗", "none"),
    ("借钱约定月息五分，受法律保护吗", "none"),
    ("给朋友借款做担保但没写保证方式，要承担什么责任", "none"),
    ("试用期最长可以约定多久", "none"),
    ("工作满一年有几天年休假", "none"),
    ("侮辱诽谤他人构成什么罪", "none"),
    ("股东抽逃出资要承担什么责任", "none"),
    ("专利权被侵犯可以要求哪些赔偿", "none"),
    ("人民检察院提起公益诉讼的案件范围", "none"),
]


def main():
    bad = []
    print("=" * 88)
    for q, want in CASES:
        a = judge(q)
        ok = a.need == want
        mark = "✓" if ok else "✗"
        if not ok:
            bad.append((q, want, a.need))
        ask = "[追问]" if a.ask else ""
        print(f"{mark} {a.need:<9}{ask:<7}{q}")
        if not ok:
            print(f"    期望 {want}，理由 {a.reason[:70]}")
    print("-" * 88)
    print(f"单测 {len(CASES) - len(bad)}/{len(CASES)}")

    # 30 题回归
    print("\n30 题回归（期望全部 none）")
    ev = [json.loads(l) for l in open("eval_set.jsonl", encoding="utf-8")]
    miss = []
    for i, d in enumerate(ev, 1):
        a = judge(d["q"])
        if a.need != "none":
            miss.append((i, d["q"], a.need, a.topics))
    print(f"  误追问 {len(miss)}/{len(ev)}")
    for i, q, n, t in miss:
        print(f"    {i:2d}. [{n}] {'、'.join(t)}  {q}")
    return 0 if not bad and not miss else 1


if __name__ == "__main__":
    sys.exit(main())
