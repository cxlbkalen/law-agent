# -*- coding: utf-8 -*-
"""可答性判定：这批法条能不能回答这个问题。

针对实测到的一类硬伤——**管辖错位**。问「如何申请美国旅游签证」，
系统返回 5 条《出境入境管理法》，分数 0.916（比很多正常问题的真答案还高），
但那部法管的是中国公民出境和外国人入境中国，一个字都没提美国。
用户会拿到一个语气确定、管辖范围完全错误的答案。

为什么不能靠分数拦：实测这批法条的 Top1 是 0.916，落差 0.351，
而正常问题的 Top1 是 0.97、落差 0.015 —— **落差反而更大**。
cross-encoder 只知道"签证"这个词撞上了，不知道"美国签证"归美国管。

所以判据必须落在实体上：**问题里的管辖主体，在入选法条里出现了吗**。
  美国签证 → "美国" 在《出境入境管理法》中出现 0 次 → 不适用
  外国人在中国就业 → 无具体国名，不触发
  香港公司在深圳设立分公司 → "香港" 在相关法条里出现 → 不拒（法域不同，只提示）

宁可漏判不可误拒：把能答的问题拒了，比答不全面更伤。
"""
import re

# 常见国家/地区（用于识别"问的是外国法"）。刻意不含"中国"。
FOREIGN = {
    "美国", "日本", "韩国", "朝鲜", "英国", "法国", "德国", "意大利", "西班牙",
    "葡萄牙", "荷兰", "比利时", "瑞士", "瑞典", "挪威", "丹麦", "芬兰", "奥地利",
    "波兰", "希腊", "俄罗斯", "乌克兰", "加拿大", "澳大利亚", "新西兰",
    "新加坡", "马来西亚", "泰国", "越南", "菲律宾", "印度尼西亚", "印尼",
    "印度", "巴基斯坦", "孟加拉", "斯里兰卡", "缅甸", "柬埔寨", "老挝",
    "巴西", "阿根廷", "智利", "墨西哥", "秘鲁", "哥伦比亚",
    "南非", "埃及", "尼日利亚", "肯尼亚", "土耳其", "以色列", "伊朗",
    "伊拉克", "沙特", "阿联酋", "卡塔尔", "哈萨克斯坦",
    "欧盟", "欧洲", "北美", "东南亚",
}

# 港澳台：同属中国，但法域不同。不拒答，只提示"内地法律可能不适用"。
HMT = {"香港", "澳门", "台湾"}

# 出现这些词，说明问的是"外国的法律程序"，而不是"涉外的中国法程序"
FOREIGN_LAW_CUES = ("法律", "法", "法院", "签证", "绿卡", "移民", "国籍",
                    "注册", "设立", "登记", "离婚", "结婚", "继承", "税",
                    "商标", "专利", "仲裁", "判决")

# 中国主体/境内语境：出现这些时，"去X国"多半是在问中国法（出境手续）
DOMESTIC_CUES = ("中国公民", "我国", "境内", "在华", "在中国", "内地",
                 "出境", "入境", "护照", "驻华")

_APPLY = r"(申请|办理|申办|如何|怎么|怎样|需要|可以)"


class Verdict:
    __slots__ = ("ok", "level", "reason", "places")

    def __init__(self, ok=True, level="ok", reason="", places=None):
        self.ok = ok
        self.level = level          # ok / warn / refuse
        self.reason = reason
        self.places = places or []

    def __repr__(self):
        return f"<Verdict {self.level} {self.reason}>"


def _near(text, place, cues, window=4):
    """place 与 cue 的词距是否在 window 之内（任一方向）。

    "美国旅游签证" → 美国…签证 距 2 → 命中
    "中国公民去美国旅游需要签证" → 美国…签证 距 4，且含 DOMESTIC_CUES → 不判域外
    """
    for m in re.finditer(re.escape(place), text):
        lo = max(0, m.start() - window)
        hi = min(len(text), m.end() + window)
        seg = text[lo:hi]
        if any(c in seg for c in cues):
            return True
    return False


def judge(query, clauses, texts=None):
    """clauses 是 context.Clause 列表；texts 是它们的正文（可外部传入省重复拼接）。"""
    body = texts if texts is not None else "".join(c.text for c in clauses)
    q = query or ""

    places = [p for p in FOREIGN if p in q]
    hmt = [p for p in HMT if p in q]

    if places:
        # 中国主体语境下"去X国"是在问中国出境手续，不是问外国法
        domestic = any(c in q for c in DOMESTIC_CUES)
        foreign_ctx = [p for p in places if _near(q, p, FOREIGN_LAW_CUES)]
        applied = bool(re.search(_APPLY, q))
        # 法条里有没有提到这个国家——提到了说明相关条文确实涉外
        mentioned = [p for p in places if p in body]

        if foreign_ctx and not domestic and not mentioned:
            miss = "、".join(foreign_ctx)
            return Verdict(False, "refuse",
                           f"问题涉及{miss}的法律程序，但检索到的条文均为中国境内法规定，"
                           f"未涉及{miss}；该问题超出本库收录范围（仅收中国现行法律法规）。",
                           foreign_ctx)
        if foreign_ctx and not mentioned:
            miss = "、".join(foreign_ctx)
            return Verdict(True, "warn",
                           f"问题涉及{miss}，下列条文仅规定中国境内情形，"
                           "未必适用于境外事务。", foreign_ctx)
        if applied and not mentioned and not domestic:
            return Verdict(True, "warn",
                           "问题涉及境外事务，下列条文可能不适用于境外情形。", places)

    if hmt:
        name = "、".join(hmt)
        return Verdict(True, "warn",
                       f"问题涉及中国{name}，其法律体系与内地不同，"
                       "下列内地条文仅供参考，不一定直接适用。", hmt)

    return Verdict(True, "ok", "", [])
