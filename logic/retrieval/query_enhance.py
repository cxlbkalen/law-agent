# -*- coding: utf-8 -*-
"""查询增强：在 LAW_RAG 自己的改写之前，补一层"意图 + 实体 + 地域"规则。

为什么不改 LAW_RAG
------------------
它的 Rewriter 是别人写好的完整系统（口语归一 + 概念化 + 多路子查询），
本层不碰它。实测发现两个它覆盖不到的缺口：

1. **词条不命中**：词表里有「被人打了 → 人身损害 侵权 赔偿」，
   但用户说「被别人打伤了，鼻子流血」字面匹配不上，归一那步空转，
   只剩下身体部位词「鼻子」走 BM25，把检索带偏。
2. **地域不过滤**：地方法规占语料 90.5%，用户没提地名时
   `Filters.regions` 为空，auto_relax 又会在命不够时放宽地域，
   家暴条例（含"出警/伤情鉴定/就医"，与伤情问题字面高度重合）
   就挤进池子，把全国性法律挤出去。

地域是全局规则，不是主题例外
--------------------------
**只要用户没有明确说出地名，一律只检索全国性法律**——不管问的是伤情、
合同、婚姻还是知识产权。地方法规只在用户点名地区时才放行，
而且优先检索该地区的法规。这一条既保证答案不被 90.5% 的地方库淹没，
也省掉绝大部分 BM25 / 向量候选集的开销。

本层全是确定性规则，零模型调用、零 API 成本：
  · detect_region()  从原话里认出用户明确点名的省/市；
  · enhance()        补法律实体 + 决定地域过滤（默认全国）；
  · QueryPlan        把意图/实体/地域交给 LawRAGEngine。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

# ------------------------------------------------------------------ 主题规则
# 每条主题：命中任一 cue 即触发；expansion 是补进检索词的法律实体；
# laws 是期望命中的法名（用于结果校验，不直接喂给检索）。
@dataclass(frozen=True)
class ThemeRule:
    name: str
    cues: tuple[str, ...]
    expansion: str
    laws: tuple[str, ...] = ()


THEME_RULES: tuple[ThemeRule, ...] = (
    ThemeRule(
        name="伤情/斗殴",
        cues=("打伤", "被打", "被人打", "打人", "殴打", "鼻骨", "流血",
              "鼻血流", "揍", "动手打", "故意伤害", "身体伤害", "打我",
              "被人揍", "被打伤"),
        expansion="殴打他人 故意伤害 人身损害赔偿 治安管理处罚法 民法典侵权责任编 伤情鉴定",
        laws=("中华人民共和国治安管理处罚法", "中华人民共和国民法典"),
    ),
    ThemeRule(
        name="交通事故",
        cues=("车祸", "交通事故", "撞伤", "肇事", "追尾"),
        expansion="交通事故 人身损害赔偿 道路交通安全法 民法典侵权责任编 责任认定",
        laws=("中华人民共和国道路交通安全法", "中华人民共和国民法典"),
    ),
    ThemeRule(
        name="劳动争议",
        cues=("拖欠工资", "欠薪", "不给工资", "辞退", "开除", "被迫离职",
              "调岗降薪", "竞业限制", "不签劳动合同"),
        expansion="劳动争议 劳动合同 经济补偿 劳动仲裁 劳动合同法",
        laws=("中华人民共和国劳动合同法", "中华人民共和国劳动争议调解仲裁法"),
    ),
)

# 地名识别：仅在用户明确点名时放开地方库。省级名 + 常见城市。
_REGION_WORDS = (
    "北京", "上海", "天津", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江",
    "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南",
    "广东", "广西", "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海",
    "内蒙古", "西藏", "宁夏", "新疆",
    "保定", "石家庄", "太原", "沈阳", "大连", "长春", "哈尔滨", "南京", "苏州",
    "杭州", "宁波", "合肥", "福州", "厦门", "南昌", "济南", "青岛", "郑州",
    "武汉", "长沙", "广州", "深圳", "佛山", "成都", "贵阳", "昆明", "西安",
    "兰州", "海口", "无锡", "温州", "东莞", "中山", "烟台", "潍坊",
)


@dataclass
class QueryPlan:
    """增强结果。expanded 交给 LAW_RAG，filters 交给 LawRAGEngine。"""

    original: str
    expanded: str
    theme: str = ""
    laws: tuple[str, ...] = ()
    region: str = "全国"          # 默认全国；只有用户点名地名才改成该地名
    time_scope: str = "current"   # current / historical
    year: int = 0
    allow_superseded: bool = False
    mixed_time: bool = False      # 同时问"当时"和"现在/现行"
    temporal_note: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "original": self.original, "expanded": self.expanded,
            "theme": self.theme, "laws": list(self.laws),
            "region": self.region, "notes": list(self.notes),
            "time_scope": self.time_scope, "year": self.year,
            "allow_superseded": self.allow_superseded,
            "mixed_time": self.mixed_time,
            "temporal_note": self.temporal_note,
        }


def detect_region(text: str) -> str:
    """只认用户明确写出的地名；'我在这儿'这种模糊指代不算。"""
    for w in _REGION_WORDS:
        if w in text:
            return w
    return ""


_HISTORY_MARKERS = (
    "当时", "那年", "当年", "以前", "此前", "历史上", "旧法", "老法",
    "已废止", "废止前", "法不溯及既往", "那会儿", "当时法律",
)

# 历史场景的最小线索补词。只做规则扩展，不追求穷尽。
_LEGACY_CUES = ("抵押", "借来的车", "借车", "房屋买卖", "继承", "婚姻", "合同")
_LEGACY_EXPANSION = "当时有效法律 历史法 已废止 法不溯及既往 物权法 担保法"


def detect_time_scope(text: str) -> tuple[str, int, str]:
    """识别历史时点。返回 (scope, year, note)。纯规则，零模型调用。

    用户问「2015 年当时怎么规定、现在又怎么算」时，不能只放行现行有效法：
    那等于把历史法条全部过滤掉，再用现行法倒套过去——这是法律正确性红线。
    """
    s = str(text or "")
    years = [int(y) for y in re.findall(r"(?:19|20)\d{2}", s)]
    now = date.today().year
    past = [y for y in years if y < now]
    marker = next((m for m in _HISTORY_MARKERS if m in s), "")
    if past or marker:
        year = min(past) if past else 0
        note = (f"识别历史时点 {year} 年" if year else f"识别历史表达「{marker}」")
        note += "；检索须放行已废止法，并区分当时适用法与现行法"
        return "historical", year, note
    return "current", 0, ""


def enhance(query: str, *, region_hint: str = "") -> QueryPlan:
    """对 planner 给出的检索词做增强。纯规则，永不抛异常。

    region_hint 是用户原始问题。Planner 改写检索词时经常把"保定"丢掉，
    地域是会话级事实，不能跟着子任务措辞漂移，所以单独从原话里认。
    """
    q = (query or "").strip()
    plan = QueryPlan(original=q, expanded=q)
    if not q:
        return plan

    region = detect_region(q) or detect_region(region_hint)
    if region:
        plan.region = region
        plan.notes.append(f"用户点名地域「{region}」，优先检索该地区法规")
    else:
        # 全局默认：没说地区就绝不带地方法规进池子。
        # 这是资源优化的主开关——地方法规占 90.5% 语料，
        # 不挡住它，BM25/向量召回大半算力都花在永远用不上的候选上。
        plan.notes.append("未指定地域，默认只检索全国性法律（地方法规不进池）")

    scope, year, note = detect_time_scope(q + " " + (region_hint or ""))
    plan.time_scope, plan.year, plan.temporal_note = scope, year, note
    if scope == "historical":
        plan.allow_superseded = True
        plan.mixed_time = any(w in q for w in ("现在", "现行", "如今", "目前", "今天"))
        plan.notes.append(note)
        if plan.mixed_time:
            plan.notes.append("同时询问历史与现行，检索需双路召回")
        adds = ["当时有效法律", "历史法", "法不溯及既往"]
        if any(cue in q for cue in _LEGACY_CUES):
            adds.extend(w for w in _LEGACY_EXPANSION.split()
                        if w not in adds and w not in q)
        missing = [w for w in adds if w not in q]
        if missing:
            plan.expanded = plan.expanded + " " + " ".join(missing)

    for rule in THEME_RULES:
        if not any(cue in q for cue in rule.cues):
            continue
        plan.theme = rule.name
        plan.laws = rule.laws

        # 已经在 query 里的实体不重复追加（避免拉长 BM25 摊平权重）
        missing = [w for w in rule.expansion.split() if w not in q]
        if missing:
            plan.expanded = q + " " + " ".join(missing)
            plan.notes.append("补法律实体：" + " ".join(missing))
        break

    return plan
