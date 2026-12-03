# -*- coding: utf-8 -*-
"""看核心法律名词里还有多少被 pkuseg 标成了非名词词性、从而被白名单挡掉。"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jieba
import jieba.posseg as pseg
jieba.setLogLevel(60)

KEEP = {"n", "nr", "ns", "nt", "nz", "ng", "vn", "an", "i", "j", "l", "eng"}
WORDS = """合同 协议 条款 房屋 房产 遗嘱 婚姻 夫妻 子女 父母 股东 工资 保险
押金 定金 彩礼 借款 欠条 借条 收据 发票 病历 鉴定 证据 仲裁 诉讼 判决 裁定
物业 房东 租客 中介 开发商 业主 员工 老板 公司 个体户 劳动合同 集体合同
工期 工程质量 装修 承揽 劳务 派遣 试用期 社保 公积金 工伤 退休 抚恤
侵权 违约 赔偿 补偿 精神损害 名誉 隐私 肖像 著作权 商标 专利 商业秘密
继承 遗赠 收养 抚养权 监护 探望权 赡养 扶养 离婚 分居 家庭暴力""".split()

bad = []
for w in WORDS:
    tag = "?"
    for t, f in pseg.cut(w):
        if t == w:
            tag = f
            break
    if tag not in KEEP:
        bad.append((w, tag))

print(f"共 {len(WORDS)} 个，被挡掉 {len(bad)} 个：")
for w, t in bad:
    print(f"  {w:<10}{t}")
print()
print(" ".join(w for w, _ in bad))
