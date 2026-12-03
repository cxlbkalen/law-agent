# -*- coding: utf-8 -*-
"""PII 脱敏：写盘之前把能识别到具体人的号码遮掉。

为什么放在落盘这一层，而不是入口
--------------------------------
入口脱敏会让**当轮**的分析质量下降：律师做分析需要"谁是劳动者、欠了几个月、
哪天离职"，把日期和身份信息抹平，模型就只能写空话。真正的风险在于这些信息
被**长期留存**——`.data/memory` 里的会话、`.data/traces` 里的日志，都会被
后续会话、同事排障、日志采集反复读取。所以策略是：

    内存里保留原文（当轮分析用），落盘时脱敏（长期留存用）。

脱敏是**可逆的手工核对**，不是不可逆的哈希：`138****8000` 让人一眼看出
"这里原本有个手机号，尾号 8000"，需要时能找当事人确认；哈希成一串十六进制
则既占空间又没法用。

刻意不做的三件事
----------------
1. **不遮姓名**。"张三欠我钱"里的"张三"是法律关系的主体，遮掉之后整段分析
   就没了主语；而且中文姓名与普通词的边界太模糊，误伤率极高。
2. **不遮省/市/区县与日期**。管辖与时效要靠它们，遮掉就没法分析了；
   但详细门牌（路号、楼栋、房号）会遮——那才是真正能定位到某一户的信息。
3. **不遮金额与姓名**。金额是争议标的，姓名是法律关系的主体（见下文）。

也就是说：**遮"能直接定位到一个自然人或一份具体案卷"的标识**——证件号、
手机号、银行卡号、邮箱、车牌、案号流水、详细门牌。省市县与姓名保留。

NER（可选）
-----------
正则能覆盖结构化标识，但"住在朝阳区那套两居室"这类描述无能为力。
`set_ner_hook(fn)` 允许调用方注入自己的 NER（fn 收文本返文本），
本文件不引入任何 NLP 依赖——有现成模型就接，没有就靠正则，主流程照跑。

幂等性
------
已脱敏的文本再跑一遍必须不变。`138****8000` 不匹配手机号正则（中间是星号），
`110101********1234` 也不再被身份证规则命中，所以重启、重试、二次保存都安全。

已知代价（有意偏保守）
----------------------
16–19 位连续数字一律按卡号/证件号处理，因此**18 位的订单号、流水号也会被遮**。
区分身份证与订单号需要校验生日，但两者遮完的形状完全一样（前 6 后 4），
校验只会让代码看起来更严谨、实际不改变结果——真正需要原文排障时，
`LCA_REDACT=0` 是那个显式的出口。
"""
from __future__ import annotations

import os
import re

__all__ = ["redact", "redact_obj", "enabled", "set_ner_hook", "MASK"]

MASK = "*"


# --------------------------------------------------------------------- 规则
# 顺序有讲究：先长后短、先特异后宽泛。
# 18 位身份证必须排在银行卡前面，否则会被当成银行卡只遮中间；
# 手机号必须排在银行卡前面，同理。
_ID18 = re.compile(r"(?<![0-9A-Za-z])(\d{6})(\d{8})(\d{3}[0-9Xx])(?![0-9A-Za-z])")
_MOBILE = re.compile(r"(?<!\d)(1[3-9]\d)(\d{4})(\d{4})(?!\d)")
_BANK = re.compile(r"(?<!\d)(\d{6})(\d{6,9})(\d{4})(?!\d)")
_EMAIL = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
# 车牌：省级简称汉字 + 字母 + 5~6 位，末位可为挂/学/警/港/澳
_PLATE = re.compile(
    r"(?<![京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼])"
    r"([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼])"
    r"([A-Z])[A-Z0-9]{4,5}[A-Z0-9挂学警港澳]")
# 案号：（2024）京0105民初1234号 —— 保留年份、法院代字与案由，遮流水号
_CASE_NO = re.compile(
    r"([（(]\s*\d{4}\s*[）)]\s*[\u4e00-\u9fa5]{1,10}\d{0,6}[\u4e00-\u9fa5]{0,6}?)"
    r"(\d{2,8})(号)")
# 住址：保留省/市/区与路名，遮详细门牌。管辖判断还能用，具体哪一户看不出来
_ADDR = re.compile(
    r"(?P<region>(?:[\u4e00-\u9fa5]{2,8}(?:省|市|自治区))?"
    r"(?:[\u4e00-\u9fa5]{2,8}(?:区|县|旗))?)"
    r"(?P<street>[\u4e00-\u9fa5]{1,12}(?:路|街|巷|大道|小区|花园|苑|村|镇))"
    r"(?P<detail>[0-9\u4e00-\u9fa5]{2,30}(?:号|室|栋|幢|座|单元|层|楼))")

# NER 钩子：默认没有。调用方注入后，在正则处理完再跑一遍。
_ner_hook = None


def set_ner_hook(fn) -> None:
    """注入可选 NER：`fn(text) -> text`，负责把正则认不出的实体遮掉。

    传 None 取消。钩子抛异常会被吞掉——脱敏是保护措施，绝不能反过来把业务打断。
    """
    global _ner_hook
    _ner_hook = fn


def enabled() -> bool:
    """`LCA_REDACT=0` 可以整体关掉（排障时偶尔需要看原文，但要显式开）。"""
    return str(os.environ.get("LCA_REDACT", "1")).strip().lower() not in (
        "0", "false", "no", "off")


def _sub_id18(m: re.Match) -> str:
    return f"{m.group(1)}{MASK * 8}{m.group(3)}"


def _sub_mobile(m: re.Match) -> str:
    return f"{m.group(1)}{MASK * 4}{m.group(3)}"


def _sub_bank(m: re.Match) -> str:
    return f"{m.group(1)}{MASK * len(m.group(2))}{m.group(3)}"


def _sub_email(m: re.Match) -> str:
    return f"{m.group(1)}{MASK * 3}@{m.group(2)}"


def _sub_plate(m: re.Match) -> str:
    return f"{m.group(1)}{m.group(2)}{MASK * 3}"


def _sub_case(m: re.Match) -> str:
    return f"{m.group(1)}{MASK * max(4, len(m.group(2)))}{m.group(3)}"


def _sub_addr(m: re.Match) -> str:
    return f"{m.group('region')}{m.group('street')}〔详细门牌已隐去〕"


def redact(text: str) -> str:
    """遮蔽一段文本里的强标识。非字符串原样返回。"""
    if not text or not isinstance(text, str):
        return text
    if not enabled():
        return text
    out = _ID18.sub(_sub_id18, text)
    out = _MOBILE.sub(_sub_mobile, out)
    out = _BANK.sub(_sub_bank, out)
    out = _EMAIL.sub(_sub_email, out)
    out = _PLATE.sub(_sub_plate, out)
    out = _CASE_NO.sub(_sub_case, out)
    out = _ADDR.sub(_sub_addr, out)
    if _ner_hook is not None:
        try:
            extra = _ner_hook(out)
            if isinstance(extra, str) and extra:
                out = extra
        except Exception:      # noqa: BLE001  脱敏钩子不许打断业务
            pass
    return out


def redact_obj(value, *, _depth: int = 0):
    """递归处理 dict / list / tuple 里的字符串。

    键名不脱敏：键是字段名（`phone`、`id_card`），脱了反而看不懂结构。
    深度上限防自引用结构把栈打穿。
    """
    if _depth > 12:
        return value
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_obj(v, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_obj(v, _depth=_depth + 1) for v in value]
    return value
