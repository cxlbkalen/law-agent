# -*- coding: utf-8 -*-
"""补词典：法律行为词（违约 / 离婚 / 继承 …）在 pkuseg 里被标成 v/a，
被 KEEP_POS 白名单挡在关键词之外，导致「离婚」这种最常见的问题
BM25 那一路直接是空的。

修法不是放宽词性白名单（那会把"承担""作出"一起放进来），
而是把这些词补进 legal_terms —— Rewriter 会用 add_word(..., tag="n")
把它们登记成名词，天然通过白名单，且只影响这些词本身。

本脚本只添加"当前确实被挡掉"的词（先跑一遍词性，判断是否在 KEEP_POS 里），
不盲目堆词，避免改变无关查询的分词。
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LEX = os.path.join(HERE, "lexicon.json")

KEEP_POS = {"n", "nr", "ns", "nt", "nz", "ng", "vn", "an", "i", "j", "l", "eng"}

# 候选：法律上指"一种行为/事件"的词。多为动词词性，但都是检索里的判别词。
CANDIDATES = """
违约 离婚 继承 抚养 赡养 拖欠 欠薪 加班 打赏 泄露 盗窃 抢劫 醉驾 吸毒 重婚
受贿 行贿 贪污 侵占 挪用 敲诈 勒索 拐卖 绑架 强奸 猥亵 赌博 传销 偷税 逃税
洗钱 走私 欺诈 胁迫 伪造 殴打 遗弃 虐待 逃逸 诈骗 抄袭 诽谤 侮辱 非法拘禁
退款 退货 解雇 辞退 租住 转租 退租 群租 欠款 借款 还款 逾期 催收 断供
索赔 理赔 拒赔 追偿 垫付 抵扣 扣款 拒付 违建 漏水 采光 扰民 拆迁 征收
探望 收养 送养 遗赠 分家 析产 复婚 再婚 出轨 家暴 冷暴力 转移财产
辞工 停工 复工 讨薪 罢工 竞业 跳槽 泄密 抄袭 串标 围标 回扣 商业贿赂
骚扰 尾随 偷拍 网暴 造谣 传谣 冒用 盗用 洗稿 刷单 炒信 薅羊毛
""".split()


def main():
    lx = json.load(open(LEX, encoding="utf-8"))
    legal = list(lx["legal_terms"])

    import jieba
    import jieba.posseg as pseg
    jieba.setLogLevel(60)
    # 用干净词典先看原始词性，避免已被 add_word 的词干扰判断
    tags = {}
    for w in CANDIDATES:
        tag = None
        for t, f in pseg.cut(w):
            if t == w:
                tag = f
                break
        tags[w] = tag or "?"

    add, skip_known, skip_pos, skip_dup = [], [], [], []
    for w in CANDIDATES:
        if w in legal:
            skip_dup.append(w)
        elif tags[w] in KEEP_POS:
            skip_known.append(w)        # 本来就过得了白名单
        elif len(w) < 2:
            skip_pos.append(w)
        else:
            add.append(w)

    print(f"候选 {len(CANDIDATES)} 个")
    print(f"  已在 legal_terms      {len(skip_dup)}")
    print(f"  词性本就可过白名单     {len(skip_known)} → {' '.join(skip_known)}")
    print(f"  需要补入              {len(add)} → {' '.join(add)}")
    print()
    print(f"{'词':<10}{'原词性':>6}")
    for w in add:
        print(f"{w:<10}{tags[w]:>6}")

    if not add:
        print("\n无需改动")
        return

    shutil.copy2(LEX, LEX + ".bak")
    lx["legal_terms"] = legal + add
    json.dump(lx, open(LEX, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n已写入 {LEX}（备份 {os.path.basename(LEX)}.bak）")
    print(f"legal_terms {len(legal)} → {len(lx['legal_terms'])}")


if __name__ == "__main__":
    main()
