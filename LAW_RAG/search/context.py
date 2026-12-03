# -*- coding: utf-8 -*-
"""检索链最后一段：把重排结果拼成可以直接喂给模型的法条上下文。

前面五段解决"找得到、排得对"，这一段解决"给模型看什么"。看着像纯粹的字符串拼接，
实际有四个坑，每一个都会让模型答错：

1. **切片 ≠ 法条**。480 字切片横跨 4–6 条法条，整块塞给模型，答案会被无关条文稀释，
   模型还容易引错条号。所以按条拆开，只给命中的那一条（重排已经算出了是哪一条）。
2. **同一条可能被切在两个切片里**。切片 450 字、重叠 60 字，正常情况够；但条文中途
   断开时，`第X条` 的正文会在切片末尾被截断，模型读到半句话。这里查同 doc 的邻接
   切片做补全，取最长的版本。
3. **同一条会被召回两次**。重叠切片意味着 Top5 里可能有两片都含第 282 条。按
   (法规, 条号) 去重，保留文本更完整的那份。
4. **时效和位阶必须写进上下文**。模型不知道《民法典》是法律、《宁波市电梯安全条例》
   是地方性法规，也不知道某条已废止。这些信息不写进去，它会平等对待，然后给出
   "依据《XX市条例》"这种在法律上站不住的结论。
5. **有些问题这批法条根本答不了**。问「如何申请美国旅游签证」，系统会返回 5 条
   《出境入境管理法》，分数 0.916 —— 比很多正常问题的真答案还高，但那部法一个字
   没提美国。这类"管辖错位"必须在下游拦掉，拦不住就是语气确定、范围全错的答案。
   判定逻辑在 `answerability.py`，这里只负责按判定结果决定给不给法条正文。

输出两样东西：给模型看的 `text`，和给人看的 `citations`（用于前端展示引用来源）。

用法:
  python context.py "小区电梯广告的收益归谁"
  python context.py "..." --budget 4000 --neighbors 1
  python context.py "如何申请美国旅游签证" --no-judge   # 关掉可答性判定
"""
import argparse
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from artnum import (articles as parse_articles, cn2int,   # noqa: E402
                    ART_RE, is_reference)

DEFAULT_BUDGET = 3000        # 上下文字符预算（约 2200 token）
MAX_CHUNK_CHARS = 700        # 无条号可拆时（指导案例等）单块最多给这么多
MIN_PREFIX = 30              # 首条号之前的引导段，短于此视为空白/接缝不计
SENT_END = ("。", "；", "！", "？", "”", "）")

# 位阶：给模型一个明确的效力层级，用于冲突时取舍
TIER = {
    "宪法": 1, "法律": 2, "行政法规": 3, "监察法规": 4, "司法解释": 4,
    "指导性案例": 5, "地方法规": 6,
}
# 国家法级档位（与 hybrid_search.TIER_NATIONAL_SET 一致）
NATIONAL_TIERS = {"宪法", "法律", "行政法规", "司法解释", "监察法规", "指导性案例"}

SYSTEM_PROMPT = """你是法律检索助手。回答必须严格依据下面给出的法条材料。

规则：
1. 只使用材料中的条文，不得虚构条号、法规名称或条文内容。材料里没有的，就说没有。
2. 每个结论后用 [编号] 标注依据，例如：业主共有 [1]。
3. 材料标注为「已废止」「尚未生效」「被新版取代」的，不能作为现行依据；如必须提及，要明说其效力状态。
4. 材料之间冲突时，按效力位阶取舍：法律 > 行政法规 > 司法解释 > 地方性法规。地方性法规与上位法不一致的，以上位法为准。
5. 材料不足以回答时，直接说明缺少哪方面的规定，不要用常识补足。
6. 用简洁的书面中文回答，先给结论，再列依据。"""


# ---------------------------------------------------------------- 数据结构
class Clause:
    """一条进入上下文的法条。"""
    __slots__ = ("law", "label", "no", "text", "category", "validity",
                 "publish_date", "region", "chunk_id", "score", "primary",
                 "aspect", "rank")

    def __init__(self, law, label, no, text, category, validity,
                 publish_date, region, chunk_id, score, primary=True,
                 aspect="", rank=0):
        self.law = law
        self.label = label
        self.no = no
        self.text = text
        self.category = category
        self.validity = validity
        self.publish_date = publish_date
        self.region = region or ""
        self.chunk_id = chunk_id
        self.score = score
        self.primary = primary
        self.aspect = aspect or ""      # 复合问题里这条是哪个方面的代表；空=整句命中
        # 上游（rerank_search）给出的名次。必须留着——重排是按"位阶分档 → 分数"
        # 排的，而 score 只是原始 cross-encoder 分。若在拼上下文时按 score 重排一遍，
        # 位阶加成会被整个抵消：民法典第282条（0.857）会排到杭州市条例（0.997）后面。
        self.rank = rank

    @property
    def key(self):
        # 同法规同条即同一条；条号解析失败的按 chunk 算，避免误合并
        return (self.law, self.no) if self.no else (self.law, self.chunk_id)

    @property
    def tier(self):
        return TIER.get(self.category, 9)

    def header(self):
        bits = [self.category or "法规", self.validity or "未标注"]
        if self.region and self.category == "地方法规":
            bits.insert(0, self.region.replace("地方法规", ""))
        if self.publish_date:
            bits.append(self.publish_date)
        tag = f"〔针对「{self.aspect}」〕" if self.aspect else ""
        return tag + f"《{self.law}》{self.label}｜" + "｜".join(bits)

    def cite(self):
        """前端展示用的引用条目。"""
        return {
            "law": self.law,
            "article": self.label,
            "article_no": self.no,
            "category": self.category,
            "validity": self.validity,
            "region": self.region,
            "publish_date": self.publish_date,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "primary": self.primary,
            "aspect": self.aspect,
            "text": self.text,
        }


class ContextPack:
    def __init__(self, clauses, dropped, n_candidates, notes=None):
        self.clauses = clauses
        self.dropped = dropped
        self.n_candidates = n_candidates
        self.notes = notes or []
        self.text = ""
        self.verdict = None          # answerability.Verdict，未判定时为 None
        self.aspects = []            # 复合问题拆出的事实段
        self.region_ask = None       # region_need.RegionAsk，检索前的地域判断
        self.citations = [c.cite() for c in clauses]

    @property
    def empty(self):
        return not self.clauses

    @property
    def refused(self):
        """判为不可答：text 里只有声明，没有法条正文。"""
        return bool(self.verdict is not None and self.verdict.level == "refuse")

    @property
    def n_chars(self):
        return len(self.text)

    @property
    def est_tokens(self):
        # 中文按 0.75 token/字 估（含标点与引用标记的粗略均值）
        return int(self.n_chars * 0.75)

    def messages(self, question):
        """拼成 OpenAI / Qwen 通用格式。"""
        user = f"【法条材料】\n{self.text}\n\n【问题】\n{question}"
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]

    @property
    def region_question(self):
        """检索前判断出"需要案发地"时，该回给用户的那句追问。"""
        a = self.region_ask
        return a.question if (a is not None and a.ask) else ""


# ---------------------------------------------------------------- 内部工具
_CN_DIGIT = "零一二三四五六七八九"


def _int2cn(n):
    """1..9999 → 中文数字，用来给"首条之前的引导段"标条号。"""
    if not n or n <= 0:
        return str(n)
    out, zero = "", False
    for val, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d = n // val % 10
        if d:
            if zero and out:
                out += "零"
            out += _CN_DIGIT[d] + unit
            zero = False
        elif out:
            zero = True
    return out


def _leading_prefix(text):
    """第一个「第X条」之前的文本。

    切片按 450 字硬切，起点常落在某条中间，于是这一块的开头是被切断的上一款——
    它有自己的条号，但没有条号标记。`artnum.articles()` 只返回标记之后的内容，
    这段就会被整段丢掉，而它往往正是最相关的一段。

    实例：宁波市电梯安全条例 L17185-c010 开头两句讲"利用住宅小区电梯投放商业
    广告的收入可以优先用于电梯维护保养"，随后才是第二十四条（使用电梯的禁止行为）。
    按标记拆只剩第二十四条，广告那段没了。
    """
    if not text:
        return ""
    marks = [m for m in ART_RE.finditer(text) if not is_reference(text, m.start())]
    if not marks:
        return ""
    return text[:marks[0].start()].strip()
def _looks_truncated(text):
    """条文中途断掉时，末尾不会是句读。用来决定要不要去邻接切片找全文。"""
    t = (text or "").rstrip()
    return bool(t) and not t.endswith(SENT_END)


def _neighbor_text(con, doc_id, no, exclude, limit=3):
    """同 doc 里还覆盖该条号的切片，用来补全被切断的条文。"""
    if con is None or not no:
        return ""
    rows = con.execute("""
        SELECT chunk_id, text FROM chunks
        WHERE doc_id = ? AND first_no IS NOT NULL AND last_no IS NOT NULL
          AND first_no <= ? AND last_no >= ? AND chunk_id != ?
        ORDER BY chunk_index LIMIT ?
    """, (doc_id, no, no, exclude, limit)).fetchall()
    best = ""
    for cid, text in rows:
        for label, n, body in parse_articles(text or ""):
            if n == no and len(body) > len(best):
                best = body
    return best


def _clauses_of(row, score, con, neighbors=0, rank=0):
    """把一条召回结果展开成若干条法条。"""
    law = row.get("title") or ""
    base = dict(category=row.get("category") or "", validity=row.get("validity") or "",
                publish_date=row.get("publish_date") or "",
                region=row.get("region") or "",
                chunk_id=row.get("chunk_id") or "", score=score, rank=rank,
                aspect=row.get("_aspect") or "")
    parsed = parse_articles(row.get("text") or "")

    # 拆不出条号：指导性案例、罪名意见、修正案草案说明这类，整块给但限长
    if not parsed:
        body = (row.get("text") or "").strip()
        cat = row.get("category") or ""
        if cat == "指导性案例":
            # 案例没有条文结构，元数据里的 first/last 常来自"关联索引"的引用，
            # 照着写成"第十七条至第82条"会让人误以为是案例正文的条号范围
            label = "（案例全文）"
        else:
            fa, la = row.get("first_article"), row.get("last_article")
            if fa and la and la != fa:
                label = f"{fa}至{la}"
            else:
                label = fa or "（全文）"
        return [Clause(law, label, row.get("first_no"), body[:MAX_CHUNK_CHARS],
                       **base)]

    # 重排算出中标的那一条，优先用它；没有就退回块内第一条
    best = row.get("_best_seg")
    # 精确条号查询（"民法典第577条"）跳过了重排，没有 _best_seg，
    # 但用户问的是哪一条是确定的——按用户点名的条号取，别退回块内第一条
    exact = row.get("_exact_article") or []
    target = None
    if exact:
        target = next((a for a in parsed if a[1] in exact), None)
    if target is None and best:
        blabel = best[0]
        target = next((a for a in parsed if a[0] == blabel), None)
        if target is None:                      # 标签写法不一致时按条号找
            bno = cn2int(blabel[1:-1])
            target = next((a for a in parsed if a[1] == bno), None)
    if target is None:
        target = parsed[0]

    # 首条号之前的引导段属于上一条（被切片切断的那一截），单独成条。
    # 三种情形：
    #   有 _best_seg          → 引导段只是上下文条（模型没给它打过分）
    #   无 _best_seg 有引导段 → 归因不明，引导段先当命中条，块内条文降级
    #                         （宁波 L17185-c010 就是这种：广告内容在引导段，
    #                           第二十四条却是"禁止行为"，不降级会挤掉正解）
    #   无 _best_seg 无引导段 → 块内第一条按命中条
    # 精确条号查询不取引导段：用户点名了第577条，前一条的残段只会是噪声。
    prefix = "" if exact else _leading_prefix(row.get("text") or "")
    prefix_added = False
    out = []
    if prefix and len(prefix) >= MIN_PREFIX:
        prev_no = (parsed[0][1] - 1) if parsed[0][1] else None
        if prev_no and prev_no > 0:
            out.append(Clause(law, f"第{_int2cn(prev_no)}条", prev_no, prefix,
                              **base, primary=(best is None)))
            prefix_added = True
            if _looks_truncated(prefix):
                fuller = _neighbor_text(con, row.get("doc_id"), prev_no,
                                        row.get("chunk_id") or "")
                if len(fuller) > len(prefix):
                    out[-1].text = fuller.strip()

    # 归因不明时，块内条文降级为上下文条
    demote = bool(best is None and prefix_added)
    picked = [(target[0], target[1], target[2], not demote)]
    if neighbors:
        idx = parsed.index(target)
        for j in range(max(0, idx - neighbors), min(len(parsed), idx + neighbors + 1)):
            if j != idx:
                picked.append((parsed[j][0], parsed[j][1], parsed[j][2], False))
    for label, no, body, primary in picked:
        # 条文被切片边界切断时，去邻接切片取更完整的版本
        if primary and _looks_truncated(body):
            fuller = _neighbor_text(con, row.get("doc_id"), no,
                                    row.get("chunk_id") or "")
            if len(fuller) > len(body):
                body = fuller
        out.append(Clause(law, label, no, body.strip(), **base, primary=primary))
    return out


def _merge_adjacent(clauses):
    """同法规相邻条合并——当前不启用。

    合并会让「[1] 依据」同时对应两条法条，引用编号就对不上了；一条法条本身也就
    100–200 字，省下的标题开销不值得破坏"一个编号对应一条法条"的可核验性。
    留这个函数是为了说明这个取舍是有意为之，不是漏做。
    """
    return clauses


def _refuse_text(verdict, clauses):
    """不可答时给模型的材料——**只有声明，没有法条正文**。

    这里刻意不把检索到的条文放进去。放了就必然有概率被模型当成依据用，而这类
    问题的错法恰恰是"语气确定地援引一部管不到这里的法"。正文不给，模型想错也
    没有素材；法规名留着，是为了让用户和排查的人知道系统"找到了什么、为什么弃用"。
    """
    laws = []
    for c in clauses:
        name = f"《{c.law}》"
        if name not in laws:
            laws.append(name)
    lines = ["〔本库无法回答此问题〕", verdict.reason, ""]
    if laws:
        lines.append(f"系统检索到 {len(clauses)} 条中国法条文（"
                     + "、".join(laws[:4]) + ("等" if len(laws) > 4 else "")
                     + "），因管辖范围不符已全部移除，不得作为回答依据，"
                       "也不得据此推测境外规定。")
    lines += ["", "请向用户说明：本知识库仅收录中国现行法律法规，"
                  "该问题需要查阅相应法域的法律文本或咨询当地执业律师。"]
    return "\n".join(lines)


def _aspect_block(aspects):
    """复合问题的分解说明。

    为什么要有这一块：一句话问两件事时，重排只能保住一半——这是实测结论，且**改不掉**。
    cross-encoder 是「一条 query 对一个 passage 打一个标量」，对只覆盖一半的条文
    天生给中等分；而实验过的四条补救路径全部失败（拆句子召回、合并池重排、
    同法配额、词频挑选，见 README 5.13）。真正有效的是"把子问题改写成完整问句"，
    那需要生成式改写，不是检索层能做的。

    所以这里不做"补另一半"的假动作，只做一件确定有用的事：**告诉模型问题有两半**。
    失败模式里最危险的不是"少答一半"，是"少答一半还语气确定"——用户根本不知道少了。
    把分解摆到材料前面，缺的那半就会变成一句明确的"材料未覆盖"，而不是被悄悄合并。
    """
    if not aspects:
        return []
    lines = ["〔问题分解〕",
             f"该问题包含 {len(aspects)} 个方面："
             + "　".join(f"（{_int2cn(i)}）{a}" for i, a in enumerate(aspects, 1)) + "。",
             "下列材料可能只覆盖其中一部分。请**逐项**回答：某一项若没有对应条文，"
             "必须直接说明「材料未覆盖该方面」，不得用另一方面的条文代替，"
             "也不得把两项并成一句话作答。",
             ""]
    return lines


def _notes(clauses):
    """把"模型不可能自己知道"的法律效力信息写成注记，放在材料最前面。

    实测踩到的例子：查「小区电梯广告的收益归谁」，召回前 5 条全是地方法规
    （杭州/周口/宁波/扬州/德阳）。把五座城市的规定并列摆给模型，它会当成一条
    通用规则来答；而地方性法规只在**本行政区域**内有效，跨市援引在法律上不成立。
    这不是排序问题——上游没召回《民法典》第 282 条（已知召回漏），下游必须兜住。
    """
    notes = []
    if not clauses:
        return notes

    local = [c for c in clauses if c.category == "地方法规"]
    national = [c for c in clauses if c.category in NATIONAL_TIERS]

    if local and not national:
        notes.append("入选材料全部为地方性法规，仅在其所属行政区域内有效，"
                     "不能作为全国通用依据；回答需注明适用范围。")
    regions = sorted({(c.region or "未标注地域").replace("地方法规", "") for c in local})
    if len(regions) > 1:
        notes.append(f"入选的地方性法规分属 {len(regions)} 个不同行政区域"
                     f"（{'、'.join(regions)}），彼此不构成补充关系，不得互相援引。")

    bad = [c for c in clauses if c.validity and c.validity != "有效"]
    if bad:
        states = sorted({c.validity for c in bad})
        notes.append(f"材料中含 {'、'.join(states)} 的条文，不得作为现行有效依据。")

    if any(c.category == "指导性案例" for c in clauses):
        notes.append("指导性案例不是法条，仅具参照效力，不得作为裁判依据直接援引。")

    # 位阶落差：既给了法律又给了地方规定时，提醒上位法优先
    if local and national:
        notes.append("材料同时包含国家法与地方性法规，冲突时以上位法为准。")
    return notes


# ---------------------------------------------------------------- 主入口
def build_context(results, budget_chars=DEFAULT_BUDGET, neighbors=0,
                  conn=None, max_per_law=0, drop_low_tier=False, query=None,
                  region_ask=None):
    """results 是 rerank_search 的返回：[(score, row, bypass), ...]。

    budget_chars  字符预算，超了就停（整条法条为单位，绝不截半句）
    neighbors     命中条前后各带几条（0 = 只给命中的那条）
    max_per_law   同一部法规最多占几条，0 = 不限
    drop_low_tier 丢掉地方性法规（用户明确只问国家法时用）
    query         原始问题，给了才做可答性判定；None 则只拼材料不判
    region_ask    region_need.RegionAsk。判为"必须给地区却没给"时，
                  材料前会加一行限定——不给正文是错的（国家原则仍然有用），
                  但让模型把地方标准当全国规则来答更错。
    """
    own_con = False
    if conn is None:
        try:
            from hybrid_search import SQLITE
            conn = sqlite3.connect(f"file:{SQLITE}?mode=ro", uri=True, timeout=30)
            own_con = True
        except Exception:
            conn = None

    try:
        pool = []
        for rank, item in enumerate(results):
            score, row = (item[0], item[1]) if isinstance(item, tuple) else (0.0, item)
            if drop_low_tier and (row.get("category") or "") not in NATIONAL_TIERS:
                continue
            pool.extend(_clauses_of(row, float(score or 0.0), conn, neighbors,
                                    rank=rank))

        # 去重：同法规同条只留文本更完整的那份（重叠切片会重复召回同一条）
        dedup = {}
        for c in pool:
            old = dedup.get(c.key)
            if old is None or len(c.text) > len(old.text):
                dedup[c.key] = c
        ordered = sorted(dedup.values(),
                         key=lambda c: (1 if c.aspect else 0, c.rank, -c.score,
                                        0 if c.primary else 1,
                                        c.tier, c.law, c.no or 0))

        # 按预算装，整条法条为单位
        kept, used, dropped, per_law = [], 0, [], {}
        for c in ordered:
            if max_per_law and per_law.get(c.law, 0) >= max_per_law:
                dropped.append(c)
                continue
            cost = len(c.header()) + len(c.text) + 8
            if kept and used + cost > budget_chars:
                dropped.append(c)
                continue
            kept.append(c)
            used += cost
            per_law[c.law] = per_law.get(c.law, 0) + 1

        # 降级标记事后复核：若同一块里没有别的命中条留下（引导段在做同条去重时
        # 被并掉了），那这条就是该块的唯一代表，不该继续挂着"相邻"的名分。
        kept_primary = {c.chunk_id for c in kept if c.primary}
        for c in kept:
            if not c.primary and c.chunk_id not in kept_primary:
                c.primary = True

        pack = ContextPack(kept, dropped, len(pool), notes=_notes(kept))
        pack.region_ask = region_ask
        # 判为"必须给地区但没给"：正文照给（国家原则有用），但先声明适用范围。
        # 不声明的话，模型会把山东的供暖退费比例当成全国规则答出去。
        if region_ask is not None and region_ask.blocking and not region_ask.provided:
            pack.notes.insert(0, "未提供案发地。本题的具体标准由地方规定，"
                                 "以下为国家层面的一般规定，实际适用需以案发地规定为准。")

        # 可答性判定：管辖范围对不上时，不给法条正文。
        # warn 的理由并进〔效力提示〕——它属于"模型不可能自己知道"的那一类信息。
        if query:
            from answerability import judge
            pack.verdict = judge(query, kept, texts="".join(c.text for c in kept))
            if pack.verdict.level == "warn" and pack.verdict.reason:
                pack.notes.insert(0, pack.verdict.reason)
        if pack.refused:
            pack.text = _refuse_text(pack.verdict, kept)
            return pack

        lines = []
        if query:
            from compound import split
            pack.aspects = split(query)
        lines.extend(_aspect_block(pack.aspects))
        if pack.notes:
            lines.append("〔效力提示〕")
            for n in pack.notes:
                lines.append("· " + n)
            lines.append("")
        for i, c in enumerate(kept, 1):
            lines.append(f"[{i}] {c.header()}")
            lines.append(c.text)
            lines.append("")
        pack.text = "\n".join(lines).strip()
        if pack.empty:
            pack.text = "（未检索到可用的现行法条）"
        return pack
    finally:
        if own_con and conn is not None:
            conn.close()


def context_for(query, searcher=None, reranker=None, top=5, pool=40,
                budget=DEFAULT_BUDGET, neighbors=0, judge=True,
                fill_aspects=True, ask_region=True, llm=None, **kw):
    """一条龙：地区判断 → 改写 → 召回 → 融合 → 重排 → 拼上下文。

    地区判断放在最前面，是在检索**之前**完成的。理由是实测出来的：
    30 题里有 30 题的融合池都含 ≥3 个省份的地方性法规（机动车闯红灯那题 14 个省）。
    一旦召回完成，池子本身就是"被地方条例污染"的状态，那时候再判断谁该追问，
    信号早就糊了——只能退化成每题都问。
    """
    from hybrid_search import HybridSearcher, Filters
    from rerank import Reranker, rerank_search

    s = searcher or HybridSearcher()
    rk = reranker or Reranker()
    plan = s.rewriter.rewrite(query)      # 改写只查词典，不碰库

    # ★ 检索前的地域判断
    region_ask = None
    if ask_region:
        from region_need import decide
        region_ask = decide(query, norm=plan.normalized,
                            regions=plan.regions, laws=plan.laws, llm=llm)

    f = Filters()
    if plan.regions:
        f.regions = list(plan.regions)

    aspects = []
    if fill_aspects:
        from compound import split
        aspects = split(query)

    _, cands, _, _ = s.search(query, top=pool, filters=f)
    kept, info = rerank_search(s, rk, query, top=top, pool=pool,
                               filters=f, cands=cands,
                               aspects=aspects or None)
    kw.setdefault("query", query if judge else None)
    pack = build_context(kept, budget_chars=budget, neighbors=neighbors,
                         conn=s._con(), region_ask=region_ask, **kw)
    pack.plan = plan
    pack.info = info
    return pack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--pool", type=int, default=40)
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--neighbors", type=int, default=0, help="命中条前后各带几条")
    ap.add_argument("--max-per-law", type=int, default=0)
    ap.add_argument("--no-judge", action="store_true", help="关掉可答性判定")
    ap.add_argument("--no-region", action="store_true", help="关掉检索前的地域判断")
    ap.add_argument("--show-messages", action="store_true", help="打印完整 prompt")
    args = ap.parse_args()

    pack = context_for(args.query, top=args.top, pool=args.pool,
                       budget=args.budget, neighbors=args.neighbors,
                       max_per_law=args.max_per_law, judge=not args.no_judge,
                       ask_region=not args.no_region)

    print("=" * 78)
    print(f"问题：{args.query}")
    if pack.region_ask is not None:
        a = pack.region_ask
        print(f"地区判断：{a.need}" + ("（需追问）" if a.ask else "")
              + f"  来源 {a.source}")
        print(f"          {a.reason}")
        if a.question:
            print(f"追问：{a.question}")
    print(f"改写：{pack.plan.topics}  shape={pack.plan.shape}")
    print(f"候选 {pack.info['n_cand']} 条，过阈值 {pack.info['n_pass']} 条，"
          f"进上下文 {len(pack.clauses)} 条法条")
    if pack.verdict is not None:
        print(f"可答性：{pack.verdict.level}"
              + (f" —— {pack.verdict.reason}" if pack.verdict.reason else ""))
    print(f"上下文 {pack.n_chars} 字，约 {pack.est_tokens} token"
          + (f"，预算外丢弃 {len(pack.dropped)} 条" if pack.dropped else ""))
    print("=" * 78)
    print(pack.text)

    print()
    print("-" * 78)
    print("引用表（给前端）")
    for i, c in enumerate(pack.citations, 1):
        tag = "命中" if c["primary"] else "相邻"
        print(f"  [{i}] {c['law']} {c['article']}  {c['category']}/{c['validity']}"
              f"  {c['score']}  {tag}  {c['chunk_id']}")

    if args.show_messages:
        print()
        print("-" * 78)
        print("完整 prompt")
        for m in pack.messages(args.query):
            print(f"\n### {m['role']}\n{m['content']}")


if __name__ == "__main__":
    main()
