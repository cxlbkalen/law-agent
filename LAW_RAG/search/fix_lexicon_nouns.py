# -*- coding: utf-8 -*-
"""补第二批：核心名词里被 pkuseg 误标成 a/v/b 的（合同、鉴定、判决、隐私…）。
同时把疑问填充词加进 stopwords —— 「怎么办」被标成习用语 l，会作为假关键词
混进 BM25，命中一堆无关条文。
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
LEX = os.path.join(HERE, "lexicon.json")

BAD_NOUNS = """合同 鉴定 判决 裁定 装修 承揽 派遣 退休 抚恤 精神损害 隐私
探望权 分居 扶养 探视 遗赠扶养 债权人 债务人 担保人 保证人 抵押 质押 留置
标的物 违约责任 损害赔偿 诉讼时效 上诉期 管辖 立案 强制执行""".split()

FILLERS = """怎么办 怎么样 为什么 该不该 算不算 是不是 有没有 行不行
合不合法 能不能 会不会 要不要 对不对 可不可以 有没有效 咋办 咋整
多长时间 多久 多少钱 几次 几倍""".split()


def main():
    lx = json.load(open(LEX, encoding="utf-8"))
    legal, stop = list(lx["legal_terms"]), list(lx["stopwords"])

    add_l = [w for w in BAD_NOUNS if w not in legal]
    add_s = [w for w in FILLERS if w not in stop]

    if not add_l and not add_s:
        print("无需改动"); return

    shutil.copy2(LEX, LEX + ".bak2")
    lx["legal_terms"] = legal + add_l
    lx["stopwords"] = stop + add_s
    json.dump(lx, open(LEX, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"legal_terms {len(legal)} → {len(lx['legal_terms'])}  新增 {' '.join(add_l)}")
    print(f"stopwords   {len(stop)} → {len(lx['stopwords'])}  新增 {' '.join(add_s)}")


if __name__ == "__main__":
    main()
