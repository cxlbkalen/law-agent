# -*- coding: utf-8 -*-
"""查询改写：把用户的口语提问转成可检索的结构化查询计划。

只做"理解与改写"，不做检索。输出一个 QueryPlan，供检索层多路召回后 RRF 融合。

五步：
  1. 规范化   全半角统一、去噪声
  2. 要素抽取 法规名 / 条号 / 地域 / 时间 / 效力范围
  3. 术语归一 口语 -> 法言法语（最长匹配优先）
  4. 意图判别 找法条 / 找判例 / 混合 / 程序
  5. 子查询   生成多条不同视角的 query，避免单一 query 召回不全

用法:
  python query_rewrite.py "没满2岁宝宝归谁"
  python query_rewrite.py "买到假货可以要求几倍赔偿" --json
  python query_rewrite.py --interactive
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field, asdict

HERE = os.path.dirname(os.path.abspath(__file__))
LEXICON = os.path.join(HERE, "lexicon.json")
DB = os.path.normpath(os.path.join(HERE, "..", "LAW_database", "law.db"))

# ---------------------------------------------------------------- 数字转换
CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
            "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNIT = {"十": 10, "百": 100, "千": 1000}


def cn2int(s):
    """'一百零二' -> 102；纯阿拉伯数字原样返回。"""
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total, cur = 0, 0
    for ch in s:
        if ch in CN_DIGIT:
            cur = CN_DIGIT[ch]
        elif ch in CN_UNIT:
            unit = CN_UNIT[ch]
            total += (cur or 1) * unit
            cur = 0
        else:
            return None
    return total + cur


# ---------------------------------------------------------------- 数据结构
@dataclass
class SubQuery:
    q: str                     # 查询文本
    route: str                 # vector / bm25 / exact / scoped
    weight: float              # RRF 融合权重
    why: str                   # 为什么生成这一路（可解释）
    meta: dict = field(default_factory=dict)


@dataclass
class QueryPlan:
    raw: str
    normalized: str = ""
    intent: str = "法条"            # 法条 / 判例 / 混合 / 程序
    shape: str = "mixed"            # article/term/colloquial/mixed —— 决定 BM25 与向量的权重
    laws: list = field(default_factory=list)        # 规范法规名
    articles: list = field(default_factory=list)    # 条号 int
    regions: list = field(default_factory=list)
    time_hints: list = field(default_factory=list)
    scope: str = "current"           # current / all
    topics: list = field(default_factory=list)      # 法言法语术语
    elements: dict = field(default_factory=dict)    # 案由/主体/行为
    term_hits: int = 0               # 口语映射命中数，用于判形态
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)       # 改写轨迹
    subqueries: list = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        d["subqueries"] = [asdict(s) if not isinstance(s, dict) else s for s in self.subqueries]
        return d

    def to_json(self, **kw):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, **kw)


# ---------------------------------------------------------------- 案由推断
CATEGORY_RULES = [
    ("刑事", ["罪", "量刑", "犯罪", "盗窃", "诈骗", "故意伤害", "危险驾驶", "受贿", "判刑", "刑事责任"]),
    ("劳动争议", ["劳动", "用人单位", "工资", "社保", "工伤", "辞退", "解除劳动合同", "竞业", "试用期", "上班途中"]),
    ("消费者权益", ["消费者", "假货", "欺诈", "退货", "惩罚性赔偿", "无理由", "食品", "打赏", "假冒伪劣"]),
    ("婚姻家庭", ["抚养", "离婚", "夫妻", "婚约", "彩礼", "继承", "遗嘱", "子女", "同居", "家暴"]),
    ("税收征管", ["税", "纳税", "个税", "增值税", "契税", "印花税", "扣缴"]),
    ("侵权责任", ["侵权", "损害", "人身", "名誉", "隐私", "抛掷物", "交通事故", "过错", "撞伤", "受伤", "闯红灯"]),
    ("物权与不动产", ["所有权", "共有", "业主", "租赁", "抵押", "不动产", "商品房", "物业", "住房"]),
    ("知识产权", ["专利", "商标", "著作权", "商业秘密", "不正当竞争"]),
    ("个人信息保护", ["个人信息", "隐私权", "数据", "泄露"]),
    ("公司与证券", ["公司", "股东", "清算", "破产", "法定代表人", "出资", "证券"]),
    ("借贷与金融", ["借贷", "借款", "利息", "担保", "保证", "保险"]),
    ("行政", ["行政处罚", "行政许可", "行政强制", "行政复议", "行政诉讼", "政府信息公开", "行政机关"]),
    ("程序与管辖", ["管辖", "立案", "举证", "诉讼时效", "仲裁", "上诉", "执行"]),
    ("合同纠纷", ["合同", "违约", "定金", "保证金", "解除", "履行", "价款"]),
]

SUBJECTS = ["子女", "劳动者", "用人单位", "消费者", "经营者", "出租人", "承租人",
            "业主", "物业服务人", "借款人", "出借人", "股东", "公司", "行政机关",
            "未成年人", "监护人", "夫妻", "买方", "卖方"]

# 已废止法规 -> 现行替代（检索时给出提示，并自动改检替代法）
SUPERSEDED = {
    "中华人民共和国合同法":     ("中华人民共和国民法典", "《民法典》合同编（第三编）"),
    "中华人民共和国物权法":     ("中华人民共和国民法典", "《民法典》物权编（第二编）"),
    "中华人民共和国婚姻法":     ("中华人民共和国民法典", "《民法典》婚姻家庭编（第五编）"),
    "中华人民共和国继承法":     ("中华人民共和国民法典", "《民法典》继承编（第六编）"),
    "中华人民共和国侵权责任法": ("中华人民共和国民法典", "《民法典》侵权责任编（第七编）"),
    "中华人民共和国民法通则":   ("中华人民共和国民法典", "《民法典》总则编（第一编）"),
    "中华人民共和国担保法":     ("中华人民共和国民法典", "《民法典》物权编担保物权部分 + 合同编保证合同"),
}


class Rewriter:
    def __init__(self, lexicon_path=LEXICON):
        with open(lexicon_path, encoding="utf-8") as fh:
            lx = json.load(fh)
        self.colloquial = lx["colloquial"]
        self.law_alias = lx["law_alias"]
        self.intent_words = lx["intent"]
        self.legal_terms = lx.get("legal_terms", [])
        self.stopwords = set(lx["stopwords"])
        self.regions = lx["regions"]
        # 场景→法律概念的映射（见 README 5.14）。目标端一律从法条原文抄，
        # 不写"罪名/概念名"——实测「侮辱罪 诽谤罪」检索效果反而比原句更差。
        self.concept_map = lx.get("concept_map", [])
        # 最长优先，避免"合同法"抢先匹配掉"劳动合同法"
        self._col_keys = sorted(self.colloquial, key=len, reverse=True)
        self._law_keys = sorted(self.law_alias, key=len, reverse=True)

        # 把领域术语喂给 jieba，否则"不满两周岁""建筑物区分所有权"会被切碎
        self._known = set()
        for v in self.colloquial.values():
            self._known.update(v.split())
        self._known.update(self.law_alias.keys())
        self._known.update(self.legal_terms)
        try:
            import jieba
            import jieba.posseg as pseg
            jieba.setLogLevel(60)
            for w in self._known:
                if len(w) >= 2:
                    # 必须显式给词性，否则 add_word 默认标 x，会被词性白名单过滤掉
                    jieba.add_word(w, freq=100000, tag="n")
            self._jieba = jieba
            self._pseg = pseg
        except ImportError:
            self._jieba = None
            self._pseg = None

    # 词性白名单：名词类、名动词、专名、简称、习语。纯动词（"承担""作出"）不进关键词
    KEEP_POS = {"n", "nr", "ns", "nt", "nz", "ng", "vn", "an", "i", "j", "l", "eng"}

    # 兜底模式只排虚词：副词、介词、连词、助词、代词、语气词、数词量词。
    # 不能整个放弃词性判断——"被狗咬伤了找谁赔"会抽出"了找"这种切词残渣。
    BLOCK_POS = {"d", "p", "c", "u", "ul", "ug", "uj", "ud", "uz", "r", "y", "e",
                 "o", "q", "m", "f", "w", "x", "rr", "rz", "ry"}

    # 助词打头的词多半是分词残渣："被狗咬伤了找谁赔"里 jieba 把"了/找"切成一个
    # 动词 "了找"，词性拦不住，只能按首字判断。只列纯助词，免得误伤"不当得利"。
    PARTICLE_HEAD = set("了着过的地得呢吧啊吗呀嘛")

    def _strip_law(self, text, key):
        """从主题文本里剥掉法规简称，但避开"专利权"这类由简称开头的普通名词。"""
        out, i = [], 0
        while True:
            j = text.find(key, i)
            if j < 0:
                out.append(text[i:])
                break
            tail = text[j + len(key): j + len(key) + 1]
            # "专利"+"权" = "专利权" 属于已知术语，说明这里是名词不是法规引用
            if tail and (key + tail) in self._known:
                out.append(text[i: j + len(key)])
                i = j + len(key)
                continue
            out.append(text[i:j])
            i = j + len(key)
        return "".join(out)

    # -------------------------------------------------------- 1. 规范化
    @staticmethod
    def normalize(text):
        s = unicodedata.normalize("NFKC", text or "")
        s = s.replace("\u3000", " ").replace("\xa0", " ")
        s = re.sub(r"[！？。，、；：“”‘’（）《》【】…]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    # -------------------------------------------------------- 2. 要素抽取
    def extract_articles(self, text):
        """支持「第282条」「282条」「第282条第1款」。"""
        arts = []
        for m in re.finditer(r"第\s*([0-9零一二三四五六七八九十百千两]{1,8})\s*条", text):
            n = cn2int(m.group(1))
            if n:
                arts.append(n)
        if not arts:
            for m in re.finditer(r"(?<![0-9第])([0-9]{1,4})\s*条", text):
                n = int(m.group(1))
                if 0 < n <= 3000:
                    arts.append(n)
        return sorted(set(arts))

    def extract_laws(self, text):
        """最长匹配法规别名，返回规范名并记录命中的原文。"""
        found, spans = [], []
        for key in self._law_keys:
            if key in text:
                # 已被更长的别名覆盖则跳过
                start = text.find(key)
                if any(s <= start < e for s, e in spans):
                    continue
                spans.append((start, start + len(key)))
                name = self.law_alias[key]
                if name not in found:
                    found.append(name)
        return found

    def extract_regions(self, text):
        return [r for r in self.regions if r in text]

    @staticmethod
    def extract_time(text):
        pats = [r"(\d+)\s*(?:个)?(?:月|年|日|天)", r"(?:两|三|五|十|半)\s*(?:年|个月|月|天)"]
        out = []
        for p in pats:
            out += re.findall(p, text)
        return out

    # -------------------------------------------------------- 3. 术语归一
    def normalize_terms(self, text):
        """最长匹配替换口语表达，返回 (归一文本, 命中的术语对)。"""
        hits = []
        out = text
        for key in self._col_keys:
            if key in out:
                out = out.replace(key, " " + self.colloquial[key] + " ")
                hits.append((key, self.colloquial[key]))
        # 多个映射可能落到同一个术语上（如"买到假货"和"几倍赔偿"都含"惩罚性赔偿"），去重保序
        seen, toks = set(), []
        for t in out.split():
            if t not in seen:
                seen.add(t)
                toks.append(t)
        return " ".join(toks), hits

    def extract_topics(self, normalized, strict=True):
        """从归一文本里抽法言法语术语，作为 BM25 关键词。按词性过滤虚词与纯动词。

        strict=False 时放弃词性白名单，只保留长度/停用词/数字过滤。用作兜底：
        抽不出任何词等于 BM25 那一路彻底空转，比混进两个弱词糟得多。
        """
        out = []
        if self._pseg is not None:
            for w, flag in self._pseg.cut(normalized):
                w = w.strip()
                if len(w) < 2 or w in self.stopwords:
                    continue
                if re.fullmatch(r"[0-9]+", w):
                    continue
                if w[0] in self.PARTICLE_HEAD:
                    continue
                if strict and flag not in self.KEEP_POS:
                    continue
                if not strict and flag in self.BLOCK_POS:
                    continue
                if w not in out:
                    out.append(w)
        else:
            for t in (self._jieba.cut(normalized) if self._jieba else normalized.split()):
                t = t.strip()
                if len(t) >= 2 and t not in self.stopwords and not re.fullmatch(r"[0-9]+", t):
                    if t not in out:
                        out.append(t)
        return out

    # -------------------------------------------------------- 4. 意图判别
    def detect_intent(self, text):
        low = text
        has_case = any(w in low for w in self.intent_words["case"])
        has_stat = any(w in low for w in self.intent_words["statute"])
        has_proc = any(w in low for w in self.intent_words["procedure"])
        if has_case and has_stat:
            return "混合"
        if has_case:
            return "判例"
        if has_proc:
            return "程序"
        return "法条"

    # -------------------------------------------------------- 5. 子查询
    def rewrite(self, query):
        raw = query.strip()
        plan = QueryPlan(raw=raw)

        norm = self.normalize(raw)
        plan.normalized = norm
        plan.articles = self.extract_articles(norm)
        plan.laws = self.extract_laws(norm)
        plan.regions = self.extract_regions(norm)
        plan.time_hints = self.extract_time(norm)
        plan.intent = self.detect_intent(norm)

        # 术语归一
        term_text, hits = self.normalize_terms(norm)
        if hits:
            plan.notes.append("术语归一：" + "；".join(f"{a}→{b}" for a, b in hits))

        # 剥离已识别的法规名与条号，让主题词专注于法律问题本身
        # （否则"民法典"会命中库里全部 1,260 条，把 BM25 权重摊平）
        theme = term_text
        if plan.laws:
            for key, full in self.law_alias.items():
                if full in plan.laws:
                    if key in theme:
                        theme = self._strip_law(theme, key)
                    if full in theme:
                        theme = theme.replace(full, " ")
        for a in plan.articles:
            theme = re.sub(rf"第?\s*{a}\s*条", " ", theme)
        theme = re.sub(r"\s+", " ", theme).strip()
        # 纯条号查询（"民法典第577条"）剥离后主题为空，此时不要用法规名充当关键词，
        # 否则 BM25 会命中该法规全部条文，把权重摊平。空就让它空，走 exact 路由。
        plan.topics = self.extract_topics(theme) if theme else []
        if theme and not plan.topics:
            # 白名单把词全滤光了（"被狗咬伤谁负责"：狗/n 咬伤/v 负责/v 都不在白名单）。
            # 此时不兜底的话 BM25 那一路整条空转，只剩向量单打。
            plan.topics = self.extract_topics(theme, strict=False)
            if plan.topics:
                plan.notes.append("关键词兜底（放弃词性过滤）：" + " ".join(plan.topics))
        plan.term_hits = len(hits)

        # 输入形态：决定 BM25 与向量的动态权重
        #   纯条号      -> BM25 略高或旁路向量
        #   强专业名词  -> BM25 略高
        #   大白话案情  -> 向量主导
        #   混合        -> 均分
        if plan.articles:
            plan.shape = "article"
        elif plan.term_hits >= 1:
            plan.shape = "colloquial"
        elif plan.topics:
            ratio = sum(1 for t in plan.topics if t in self._known) / len(plan.topics)
            plan.shape = "term" if ratio >= 0.5 else "mixed"
        else:
            plan.shape = "mixed"
        plan.notes.append(f"输入形态 {plan.shape}")

        # 效力范围
        if re.search(r"废止|失效|旧法|以前|原来|老法", norm):
            plan.scope = "all"
            plan.notes.append("查询涉及历史效力，召回范围放宽到含废止版本")

        # 案由与主体
        blob = term_text + " " + " ".join(plan.topics)
        for cat, kws in CATEGORY_RULES:
            if any(k in blob for k in kws):
                plan.elements["案由"] = cat
                break
        # "构成什么罪""要判几年"是强刑事信号，压过名誉权/侵权这类民事词
        if re.search(r"罪|判刑|量刑|刑事责任|判几年|坐牢", norm):
            plan.elements["案由"] = "刑事"
        subs = [s for s in SUBJECTS if s in blob]
        if subs:
            plan.elements["主体"] = subs

        # 法规已废止：提示 + 记下替代法，稍后追加一路改检
        superseded = []
        for law in plan.laws:
            if law in SUPERSEDED:
                new_law, hint = SUPERSEDED[law]
                superseded.append((law, new_law, hint))
                plan.warnings.append(f"《{law}》已废止，现行规定见{hint}")

        # ---- 生成子查询
        subs_q = []

        # S1 原句：保留用户表达，语义召回
        subs_q.append(SubQuery(q=raw, route="vector", weight=1.0,
                               why="原句，保留用户原始表达"))

        # S2 术语归一：贴法条表述
        if term_text and term_text != raw:
            subs_q.append(SubQuery(q=term_text, route="vector", weight=1.3,
                                   why="口语→法言法语，贴近法条措辞"))

        # S3 关键词：BM25 精确召回
        if plan.topics:
            kw = " ".join(plan.topics[:10])
            subs_q.append(SubQuery(q=kw, route="bm25", weight=0.9,
                                   why="术语关键词，走全文索引精确匹配"))

        # S4 结构化精确：法规 + 条号
        if plan.laws and plan.articles:
            subs_q.append(SubQuery(q=f"{plan.laws[0]} 第{plan.articles[0]}条",
                                   route="exact", weight=2.0,
                                   why="法规名+条号，走条号区间精确查询",
                                   meta={"laws": plan.laws, "articles": plan.articles}))

        # S5 限缩到指定法规：用户点名了法规时的主题检索
        topic = " ".join(plan.topics) or theme or raw
        if plan.laws and not plan.articles:
            live = [l for l in plan.laws if l not in SUPERSEDED]
            if live:
                subs_q.append(SubQuery(q=topic, route="scoped", weight=1.5,
                                       why="用户点名法规，在该法规内做主题检索",
                                       meta={"laws": live}))
            # 已废止的那部只做低权历史参考，避免旧条文盖过现行法
            for old in plan.laws:
                if old in SUPERSEDED:
                    subs_q.append(SubQuery(q=topic, route="scoped", weight=0.6,
                                           why=f"《{old}》已废止，仅作历史参考",
                                           meta={"laws": [old]}))
            # 改检替代法：这才是用户真正要的答案
            for old, new, hint in superseded:
                subs_q.append(SubQuery(q=topic, route="scoped", weight=1.6,
                                       why=f"《{old}》已废止，改检{hint}",
                                       meta={"laws": [new]}))

        # S6 判例意图：切到指导性案例
        if plan.intent in ("判例", "混合"):
            subs_q.append(SubQuery(q=term_text or raw, route="vector", weight=1.2,
                                   why="判例意图，加权指导性案例",
                                   meta={"category": "指导性案例"}))

        # S7 概念化改写：把生活场景翻转成法条措辞
        #
        # 为什么需要这一路：用户说的是场景（"电梯广告收益""电暖器爆炸"），法条写的是
        # 构成要件（"利用共有部分产生的收入""产品存在缺陷造成他人损害"）。中间那步
        # 不是同义词替换，是**法律定性**，lexicon 里"假货→假冒伪劣"那类词级映射做不到。
        # 实测（`probe_abstract_rewrite.py`）：5 道召回漏里，用原句只有 0/5 能进融合池，
        # 换成"概念+法条措辞"后 5/5 进池，向量名次从 >2000 变到 1–246。
        #
        # 只取国家级法律：概念化查询指向的就是国家法条文，让它在国家法范围内检索，
        # 不会再把地方条例拉进池子（地方条例占语料 90.5%，一旦放开就抢名额）。
        concept_hits = []
        for item in self.concept_map:
            if any(cue in norm for cue in item.get("cues", ())):
                concept_hits.append(item)
        # 一条 query 最多两路：池子固定 40，概念路太多会把原句那一路挤空
        for k, item in enumerate(concept_hits[:2]):
            subs_q.append(SubQuery(
                q=item["vector_text"], route="concept",
                weight=1.1 if k == 0 else 0.7,
                why=f"场景「{item['cues'][0]}」→ {item['concept']}",
                meta={"terms": list(item.get("terms") or ()),
                      "concept": item.get("concept") or item["id"]}))
        if concept_hits:
            plan.elements["法律概念"] = [h.get("concept") or h["id"]
                                      for h in concept_hits[:2]]
            plan.notes.append("概念化改写：" + "、".join(
                h.get("concept") or h["id"] for h in concept_hits[:2]))

        plan.subqueries = subs_q
        plan.notes.append(f"生成 {len(subs_q)} 路子查询")
        return plan


def render(plan):
    L = []
    L.append(f"原问题    {plan.raw}")
    L.append(f"规范化    {plan.normalized}")
    L.append(f"意图      {plan.intent}    效力范围 {plan.scope}    案由 {plan.elements.get('案由', '-')}")
    if plan.laws:
        L.append(f"法规      {'、'.join(plan.laws)}")
    if plan.articles:
        L.append(f"条号      第{'、'.join(map(str, plan.articles))}条")
    if plan.regions:
        L.append(f"地域      {'、'.join(plan.regions)}")
    if plan.topics:
        L.append(f"术语      {' / '.join(plan.topics[:10])}")
    for w in plan.warnings:
        L.append(f"⚠ {w}")
    L.append("子查询")
    for s in plan.subqueries:
        L.append(f"  [{s.route:<7} w={s.weight}] {s.q[:60]}")
        L.append(f"           {s.why}")
    if plan.notes:
        L.append("轨迹      " + " | ".join(plan.notes))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*", help="查询语句")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    rw = Rewriter()
    if args.interactive:
        print("输入问题，回车查看改写结果，q 退出\n")
        while True:
            try:
                q = input("问> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("q", "quit", "exit"):
                break
            if not q:
                continue
            p = rw.rewrite(q)
            print(render(p) if not args.json else p.to_json())
            print("-" * 70)
        return

    q = " ".join(args.query).strip()
    if not q:
        ap.error("请给出查询语句，或用 --interactive")
    p = rw.rewrite(q)
    print(p.to_json() if args.json else render(p))


if __name__ == "__main__":
    main()
