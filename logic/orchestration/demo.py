# -*- coding: utf-8 -*-
"""离线演示：用一个脚本化的假模型把整张图跑一遍，不花一分钱 API。

为什么要有这个：plan-and-execute 的图很容易"看起来对、跑起来卡"。真调一次 DeepSeek
只看到最终答复，看不到"第几轮、哪个任务重试了、为什么停"。给一个 `--demo`，
能把完整的 state 流转打出来，调试和验收都不用烧 token。

演示脚本刻意设计成：三个任务里只有一个需要检索（验证"不是每个子任务都跑 RAG"），
其中一个任务在三次校验里始终判为未完成（验证轮数上限与"如实承认未完成"）。
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

from retrieval import Hit, RetrievalResult

# 真实法条原文（演示也要说真话，避免用编造的法条演示）
LAODONG_50 = ("工资应当以货币形式按月支付给劳动者本人。"
              "不得克扣或者无故拖欠劳动者的工资。")
ZHONGCAI_27 = ("劳动争议申请仲裁的时效期间为一年。仲裁时效期间从当事人知道或者"
               "应当知道其权利被侵害之日起计算。劳动关系存续期间因拖欠劳动报酬发生"
               "争议的，劳动者申请仲裁不受本条第一款规定的仲裁时效期间的限制；"
               "但是，劳动关系终止的，应当自劳动关系终止之日起一年内提出。")

DEMO_PLAN = {"tasks": [
    {"id": "t1", "goal": "梳理用户已陈述的事实与时间线，确认欠薪主体与金额",
     "needs_rag": False, "query": "", "kind": "analysis",
     "done_when": "列出当事人、用工事实、欠薪月份与金额"},
    {"id": "t2", "goal": "说明工资支付义务与仲裁时效的法律依据",
     "needs_rag": True, "query": "拖欠工资 仲裁时效", "kind": "retrieve",
     "done_when": "给出具体法条名称与条号，并说明时效起算"},
    {"id": "t3", "goal": "给出可行的维权途径与需要准备的证据材料",
     "needs_rag": False, "query": "", "kind": "analysis",
     "done_when": "列出至少两条维权途径及对应材料清单"},
]}

# 争议评估类问题的演示计划：任务类型落在白名单里，两个任务一轮就完成，
# 收口时会触发对抗辩论（命中 2 条法条，满足 min_hits=2）。
DEMO_DEBATE_PLAN = {"tasks": [
    {"id": "t1", "goal": "分析双方在劳动关系性质上的争议焦点", "needs_rag": True,
     "query": "拖欠工资 仲裁时效", "kind": "analysis", "task_type": "争议焦点分析",
     "done_when": "列出争点并说明各自依据"},
    {"id": "t2", "goal": "提示主张欠薪可能遇到的风险", "needs_rag": False,
     "query": "", "kind": "analysis", "task_type": "风险提示",
     "done_when": "列出至少两条风险点"},
]}

# ---- 辩论三个角色的固定回答（其中故意混入伪造引用，用来演示闸门生效）----
DEMO_CLAIM = {
    "position": "公司连续三个月未发工资构成拖欠劳动报酬，可要求支付并申请仲裁",
    "arguments": [
        {"text": "工资应当按月支付，连续三个月未付已构成无故拖欠",
         "cited_hit_id": "H1", "requirement": "工资支付义务"},
        {"text": "仲裁时效自知道权利被侵害之日起算，本案尚在一年内",
         "cited_hit_id": "H2", "requirement": "时效"},
        # H9 不存在 → 引用闸门会丢掉这条，演示"正方编条文"被拦
        {"text": "公司还应按应付金额百分之五十以上加付赔偿金",
         "cited_hit_id": "H9", "requirement": "赔偿金"},
    ],
    "confidence": 0.75,
}

DEMO_REBUTTAL = {
    "attacks": [
        {"attack_type": "举证责任", "target_argument_idx": 0,
         "reasoning": "论点 0 直接断言存在劳动关系，但用户未提及劳动合同或社保记录，"
                      "工资流水单独不足以排除劳务关系",
         "cited_hit_id": "H1", "severity": "重大"},
        {"attack_type": "时效", "target_argument_idx": 1,
         "reasoning": "论点 1 只引用了时效起算的一般规定，未处理劳动关系终止后"
                      "应自终止之日起算的例外",
         "cited_hit_id": "H2", "severity": "致命"},
        # 轻微 + 无引用 → 保留但标"未核"
        {"attack_type": "要件缺失", "target_argument_idx": 1,
         "reasoning": "未主张具体欠薪数额，请求范围不明确",
         "cited_hit_id": "", "severity": "轻微"},
        # 重大 + 伪造引用 → 整条丢弃
        {"attack_type": "法条适用错误", "target_argument_idx": 0,
         "reasoning": "据《劳动合同法》第八十五条应加付赔偿金",
         "cited_hit_id": "H8", "severity": "重大"},
    ]
}

DEMO_ADJUDICATION = {
    "agreed_facts": ["双方存在用工关系", "连续三个月未发放工资"],
    "disputed_points": [
        {"description": "劳动关系性质是否成立",
         "advocate_view": "按月计薪并接受管理，构成劳动关系",
         "challenger_view": "缺少书面合同与社保记录，可能是劳务关系",
         "cited_hit_ids": ["H1"], "severity": "重大"},
        {"description": "仲裁时效的起算点",
         "advocate_view": "自知道权利被侵害之日起算，未超一年",
         "challenger_view": "劳动关系已终止的应自终止之日起算",
         "cited_hit_ids": ["H2"], "severity": "致命"},
        # H7 不存在 → 该争议点会被剔除，演示第三道闸
        {"description": "是否可主张加付赔偿金",
         "advocate_view": "应加付赔偿金", "challenger_view": "无法律依据",
         "cited_hit_ids": ["H7"], "severity": "重大"},
    ],
    "confidence": "中",
    "unresolved": ["当事人是否已离职、离职时间未确认"],
}


class DemoEngine:
    """假检索：固定返回两条真法条，不加载向量库。"""

    @property
    def available(self) -> bool:
        return True

    def check(self):
        return True, ""

    def search(self, query, *, top=None):
        hits = [
            Hit(title="中华人民共和国劳动法", article="第五十条", text=LAODONG_50,
                category="法律", publish_date="2018-12-29", validity="有效",
                score=0.91, routes=["bm25", "dense"]),
            Hit(title="中华人民共和国劳动争议调解仲裁法", article="第二十七条",
                text=ZHONGCAI_27, category="法律", publish_date="2007-12-29",
                validity="有效", score=0.86, routes=["dense"]),
        ]
        return RetrievalResult(query=query, hits=hits, elapsed_ms=3,
                               filters="validity=有效")


class DemoClient:
    """按"这是哪个提示词"分派预置回答的假模型。"""

    def __init__(self, debate: bool = False):
        self.cfg = SimpleNamespace(model="demo-fake-model")
        self.debate = debate          # True 时用争议评估类计划，会走对抗辩论分支
        self.calls = 0
        self.verify_calls = 0
        self.debate_calls: list[str] = []
        self._answer_index = 0

    # -- 上下文层用 complete，规划/校验/审核用 chat_json，摘要用 chat
    def complete(self, messages, **kw):
        self.calls += 1
        if kw.get("json_mode"):
            # 真实端点开 json_mode 时 content 就是 JSON 文本；假模型必须照同一形状回，
            # 否则 roles 层的 parse_json_loose 一定失败——演示模式永远跑不到辩论。
            return {"role": "assistant", "_finish": "stop",
                    "content": json.dumps(self.chat_json(messages), ensure_ascii=False),
                    "_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        user = _last_user(messages)
        if "【本轮子任务】" in user:
            content = self._task_answer(user)
        elif self.debate:
            content = self._debate_final()
        else:
            content = self._final_answer(user)
        sink = kw.get("stream_sink")
        if callable(sink) and "【本轮子任务】" not in user:
            # 演示模式也走一遍真实 SSE 的增量通道，方便本地验证前端体验。
            for i in range(0, len(content), 12):
                sink(content[i:i + 12])
        return {"role": "assistant", "content": content, "_finish": "stop",
                "_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

    def chat(self, messages, **kw):
        return "（演示模式不生成摘要）"

    def chat_json(self, messages, **kw):
        system = str((messages[0] or {}).get("content") or "")
        if "输入审核员" in system:
            return {"items": [{"i": i, "verdict": "legal_consult", "confidence": 0.95,
                               "reason": "演示模式：一律判为法律咨询",
                               "risk_tags": [], "action": "allow"}
                              for i in range(1, 9)]}
        if "任务规划" in system:
            return copy.deepcopy(DEMO_DEBATE_PLAN if self.debate else DEMO_PLAN)
        if "校验器" in system:
            self.verify_calls += 1
            return self._verify_debate() if self.debate else self._verify()
        # 辩论三个角色：顺序有讲究，"裁判"的提示词里也提到"正方论点"，先判辩手
        if "正方辩手" in system:
            self.debate_calls.append("advocate")
            return copy.deepcopy(DEMO_CLAIM)
        if "反方辩手" in system:
            self.debate_calls.append("challenger")
            return copy.deepcopy(DEMO_REBUTTAL)
        if "你是裁判" in system:
            self.debate_calls.append("judge")
            return copy.deepcopy(DEMO_ADJUDICATION)
        return {}

    # ------------------------------------------------------------------
    def _verify(self) -> dict:
        # t2 永远判未完成：用来演示"轮数用尽后如实收口"
        items = [
            {"id": "t1", "done": True, "reason": "已列出当事人、欠薪月份与金额"},
            {"id": "t2", "done": False,
             "reason": "只写了《劳动法》第五十条，没有写清仲裁时效的起算与例外"},
            {"id": "t3", "done": True, "reason": "给出仲裁与监察两条途径及材料清单"},
        ]
        missing = [i["id"] for i in items if not i["done"]]
        return {"items": items, "all_done": not missing, "missing": missing,
                "hint": "补上《劳动争议调解仲裁法》第二十七条的时效起算与例外情形" if missing else ""}

    def _verify_debate(self) -> dict:
        items = [
            {"id": "t1", "done": True, "reason": "列出了争点与各自依据"},
            {"id": "t2", "done": True, "reason": "列出了两条风险点"},
        ]
        return {"items": items, "all_done": True, "missing": [], "hint": ""}

    def _task_answer(self, user: str) -> str:
        if "争议焦点" in user:
            return ("· 争点一：劳动关系性质是否成立（已按月计薪，但无书面合同）\n"
                    "· 争点二：仲裁时效自何时起算（一般规定与终止后例外）\n"
                    "· 两条争点都指向《劳动法》第五十条与《调解仲裁法》第二十七条")
        if "风险" in user:
            return ("· 风险一：缺少书面劳动合同，需先证明劳动关系\n"
                    "· 风险二：若已离职，时效自终止之日起算，注意别过期")
        if "仲裁时效" in user or "法律依据" in user:
            return ("依据《中华人民共和国劳动法》第五十条，工资应当以货币形式按月支付，"
                    "不得克扣或无故拖欠。仲裁时效方面，目前只确认了"
                    "《劳动争议调解仲裁法》第二十七条的一般规定（一年），"
                    "尚未核对清时效起算与劳动关系存续期间的例外。")
        if "事实" in user or "时间线" in user:
            return ("· 当事人：劳动者本人与用人单位（公司）\n"
                    "· 用工事实：已建立劳动关系，按月计薪\n"
                    "· 欠薪：连续三个月未发工资，合计约 24000 元\n"
                    "· 待确认：是否已离职、有无书面劳动合同")
        return ("· 途径一：向劳动保障监察部门投诉，请求责令限期支付；材料：劳动合同、"
                "工资流水、考勤记录。\n"
                "· 途径二：申请劳动仲裁；材料：仲裁申请书、身份证明、劳动关系证明、"
                "欠薪证据。")

    def _final_answer(self, user: str) -> str:
        return (
            "## 一、结论\n"
            "公司连续三个月未发工资，属于拖欠劳动报酬，你可以直接申请劳动仲裁，"
            "也可以先向劳动保障监察部门投诉。\n\n"
            "## 二、法律依据\n"
            "《中华人民共和国劳动法》第五十条：工资应当以货币形式按月支付给劳动者本人，"
            "不得克扣或者无故拖欠劳动者的工资。\n\n"
            "## 三、风险点\n"
            "1. 时效：仲裁时效一般为一年，但拖欠劳动报酬在劳动关系存续期间不受该限制；"
            "离职的，应自终止之日起一年内提出。\n"
            "2. 举证：需证明劳动关系与欠薪事实（合同、工资流水、考勤、聊天记录）。\n\n"
            "## 四、未完成的部分\n"
            "本次分析中「说明工资支付义务与仲裁时效的法律依据」一项未完成："
            "仲裁时效的起算点与例外情形没有核对清楚。"
            "如果你已经离职，请补充离职时间，我再据此判断时效。\n\n"
            "> ⚠️ 免责提示：本内容仅为法律科普参考，不构成律师执业意见，"
            "不具备法律效力，如情况复杂，建议线下咨询执业律师。"
        )

    def _debate_final(self) -> str:
        """走过辩论之后的答复：必须逐条保留争议点，并如实写置信度。

        最后一句故意引用了一条**检索结果里没有**的条文（劳动合同法第八十五条）——
        出口终检会把它改成待核提示，演示第四道闸。
        """
        return (
            "## 一、结论与可行路径\n"
            "公司连续三个月未发工资，可要求支付；建议先固定劳动关系证据，"
            "再考虑向劳动保障监察部门投诉或申请劳动仲裁。\n\n"
            "## 二、已确认的共同事实\n"
            "- 双方存在用工关系\n"
            "- 连续三个月未发放工资\n\n"
            "## 三、争议焦点\n"
            "1. 〔重大〕劳动关系性质是否成立\n"
            "   正方：按月计薪并接受管理，构成劳动关系；"
            "反方：缺少书面合同与社保记录，可能是劳务关系。\n"
            "2. 〔致命〕仲裁时效的起算点\n"
            "   正方：自知道权利被侵害之日起算，未超一年；"
            "反方：劳动关系已终止的，应自终止之日起算。\n\n"
            "## 四、尚未查清的问题\n"
            "- 当事人是否已离职、离职时间未确认\n\n"
            "## 五、置信度\n"
            "本条分析的争议地图完整度评为「低」：存在一条致命级争点，"
            "且正方的加付赔偿金主张缺少可核对的法条依据。该档位由规则计算，"
            "不代表胜诉可能。\n\n"
            "此外，《中华人民共和国劳动合同法》第八十五条关于加付赔偿金的规定是否适用，"
            "需另行核实。\n\n"
            "> ⚠️ 免责提示：本内容仅为法律科普参考，不构成律师执业意见，"
            "如争议已进入程序，建议委托执业律师代理。"
        )


def _last_user(messages) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


def demo_deps(debate: bool = False, **kwargs):
    """装配一套完全离线的依赖，供 CLI 的 --demo 使用。

    debate=True 时换成"争议焦点分析"类的计划，收口时会触发对抗辩论分支。
    """
    from .nodes import build_deps
    from retrieval import Retriever

    client = DemoClient(debate=debate)
    return build_deps(client=client, retriever=Retriever(DemoEngine()), **kwargs)
