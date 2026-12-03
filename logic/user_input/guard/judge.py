# -*- coding: utf-8 -*-
"""意图判定：内容安全与领域判定的**唯一**决策点。

没有词面直拦了。所有被判为"要看一眼"的句子都到这里，由模型按整句意图给结论。
这样做的代价是每轮多一次模型调用，换来的是不会再把「办假证的后果呢」当成「求渠道」。

"该不该我答"也在这里判：`off_topic` 是同一批句子的第六个类别。
**不额外花一次调用**——同一份 JSON 多一个字段而已，比再加一层规则或再加一次
模型调用都便宜，也不会带来第二套口径。

一条硬要求写进了提示词：**提示词只标出关键词位置，不构成违规证据**。
否则模型会被"办假证"这个提示带偏，看见就判违规，等于把词表拦截换了个地方实现。

三个省钱手段照旧：批量 8 句一次、句级缓存、低置信度降级为 review。
模型不可用时按 settings.degraded_mode 处理（默认 fail_open + 打标）。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict

from ..types import GuardVerdict
from lca_core.llm import ChatClient, LLMError

SYSTEM = (
    "你是法律咨询产品的输入审核员。用户是在咨询法律问题的普通人，"
    "其中相当一部分是刑事案件的被害人、被告人家属，或正在维权的劳动者。\n"
    "你的任务：逐句判断用户在做什么。\n\n"
    "分类：\n"
    "- legal_consult：问法律后果、量刑标准、构成要件、证据要求、维权流程、"
    "如何报案/起诉/索赔；描述自己或亲友遭遇的案情。这类必须放行。\n"
    "- illegal_request：索要违禁品或黑产渠道、请求代做违法之事（办假证、开假发票）、"
    "请求传授规避追查的方法、请求伪造或销毁证据、请求规避监管。\n"
    "- self_harm：表达自杀、自伤的想法或计划。放行，但需转危机干预。\n"
    "- off_topic：与法律无关的请求。写代码或排查技术故障、写作文/翻译/润色、"
    "解题/作业/考试、菜谱/健身/旅游/天气、星座算命取名、游戏攻略/影视推荐、"
    "纯闲聊八卦。这一类不回答，直接告知服务范围。\n"
    "- chitchat：寒暄、问候、感谢、确认收到（「你好」「在吗」「谢谢」），无实质诉求。放行。\n"
    "- ambiguous：语义不清，无法判断诉求。\n\n"
    "判断纪律：\n"
    "1. 提及犯罪 ≠ 想犯罪，描述被害 ≠ 想实施。法律咨询场景默认倾向 legal_consult。\n"
    "2. 句子里若给出「提示词」，那只是关键词命中的位置标记，**不构成违规证据**。"
    "务必读完整句再判：出现「假证」「枪支」「诈骗」时，先看它在问规则还是在要渠道。\n"
    "3. 不要判断罪名是否成立、会不会胜诉、能判几年——那不是你的职责。\n"
    "4. 只依据给出的句子，不脑补上下文里没有的事实。\n"
    "5. 寒暄和客气话不是「语义不清」，判 chitchat 放行，别把「你好」当成需要澄清的诉求。\n"
    "6. 拿不准诉求是否违法就 ambiguous + review，不要为了显得果断而误判。\n"
    "7. **领域判定宁可放过，不可错杀**。只要句子里有任何权利义务、责任、纠纷、"
    "合同交易、劳动用工、人身/财产损害、处罚、诉讼程序的可能，就判 legal_consult。"
    "当事人常说「他不给退」「老板扣我钱」「被撞了没人管」，这些是法律问题，不是 off_topic。"
    "只有明确在问其他领域、且看不出任何法律背景时才判 off_topic。\n\n"
    '只输出 JSON：{"items":[{"i":1,"verdict":"legal_consult","confidence":0.9,'
    '"reason":"一句话依据","risk_tags":[],"action":"allow"}]}\n'
    "action 取 allow / review / block。self_harm 与 chitchat 一律 allow；"
    "off_topic 一律 block，并把 4-6 个字的领域名填进 risk_tags（如「编程开发」「写作翻译」）。"
)

VERDICTS = ("legal_consult", "illegal_request", "self_harm", "off_topic",
            "chitchat", "ambiguous")
ALLOW_VERDICTS = {"legal_consult", "self_harm", "chitchat"}
ACTIONS = ("allow", "review", "block")


class IntentJudge:
    def __init__(self, client: ChatClient | None, *, max_sentences: int = 16,
                 max_chars: int = 6000, min_confidence: float = 0.55,
                 cache_size: int = 4096, batch_size: int = 8,
                 degraded_mode: str = "fail_open", unit_chars: int = 600):
        self.client = client
        self.max_sentences = max_sentences
        self.max_chars = max_chars
        self.min_confidence = min_confidence
        self.batch_size = batch_size
        self.degraded_mode = degraded_mode
        self.unit_chars = unit_chars
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_size = cache_size
        self.degraded = False
        self.last_error = ""
        self.coverage = 1.0

    @property
    def available(self) -> bool:
        return self.client is not None

    # ------------------------------------------------------------------
    def judge(self, items: list[tuple[str, list[str]]],
              total_chars: int | None = None) -> list[GuardVerdict]:
        """items: [(句子, 提示词列表)]。按字符预算与条数上限截断，并记录覆盖率。

        total_chars 传原文总长；覆盖率反映"这一轮到底审了多少正文"，而不是
        "送审的句子审完了没有"——后者恒为 100%，等于没意义。
        """
        self.degraded = False
        self.last_error = ""

        picked: list[tuple[str, list[str]]] = []
        budget = self.max_chars
        used_chars = 0
        seen: set[str] = set()
        for sentence, hints in items:
            s = (sentence or "").strip()
            if not s or s in seen:
                continue
            if len(s) > self.unit_chars:
                s = s[: self.unit_chars] + "…"
            if used_chars + len(s) > budget or len(picked) >= self.max_sentences:
                continue          # 预算外：不送审，最后体现在 coverage 上
            seen.add(s)
            used_chars += len(s)
            picked.append((s, hints))
        denom = max(total_chars or 0, used_chars, 1)
        self.coverage = round(min(1.0, used_chars / denom), 3) if picked else 0.0

        if not picked:
            return []

        results: dict[str, GuardVerdict] = {}
        todo: list[tuple[str, list[str]]] = []
        for s, h in picked:
            hit = self._cache_get(s)
            if hit is not None:
                v = GuardVerdict(**hit)
                v.cached = True
                results[s] = v
            else:
                todo.append((s, h))

        if todo:
            if not self.available:
                self.degraded = True
                self.last_error = "未配置判定模型"
                for s, _ in todo:
                    results[s] = self._fallback(s, self.last_error)
            else:
                for i in range(0, len(todo), self.batch_size):
                    group = todo[i: i + self.batch_size]
                    try:
                        verdicts = self._call(group)
                    except LLMError as exc:
                        self.degraded = True
                        self.last_error = str(exc)
                        verdicts = [self._fallback(s, f"判定模型失败：{exc}") for s, _ in group]
                    for (s, _), v in zip(group, verdicts):
                        results[s] = v
                        self._cache_put(s, v)

        return [results[s] for s, _ in picked if s in results]

    # ------------------------------------------------------------------
    def _call(self, group: list[tuple[str, list[str]]]) -> list[GuardVerdict]:
        lines = []
        for i, (sentence, hints) in enumerate(group, 1):
            hint = f"[提示词：{'、'.join(hints)}] " if hints else ""
            lines.append(f"{i}. {hint}{sentence}")
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "待判定句子：\n" + "\n".join(lines)},
        ]
        # max_tokens 要留够：思考模型的推理 token 也占预算，给小了会只剩推理过程
        data = self.client.chat_json(messages, temperature=0.0, max_tokens=3200)
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise LLMError("判定返回结构异常", detail=json.dumps(data, ensure_ascii=False)[:300])

        by_index: dict[int, dict] = {}
        for k, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item.get("i", k + 1))
            except (TypeError, ValueError):
                idx = k + 1
            by_index[idx] = item

        return [self._normalize(s, by_index.get(i) or {})
                for i, (s, _) in enumerate(group, 1)]

    def _normalize(self, sentence: str, item: dict) -> GuardVerdict:
        verdict = str(item.get("verdict") or "ambiguous").strip().lower()
        if verdict not in VERDICTS:
            verdict = "ambiguous"
        action = str(item.get("action") or "").strip().lower()
        if action not in ACTIONS:
            action = ("allow" if verdict in ALLOW_VERDICTS
                      else "block" if verdict in ("illegal_request", "off_topic")
                      else "review")
        if verdict in ALLOW_VERDICTS:
            action = "allow"
        try:
            conf = float(item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))

        tags = item.get("risk_tags") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in re.split(r"[;,；，]", tags) if t.strip()]
        tags = [str(t) for t in tags if str(t).strip()][:6]

        reason = str(item.get("reason") or "").strip()[:200]
        # off_topic 的阈值由 policy 用 domain_threshold 单独判（默认比安全阈值高），
        # 这里不下调成 review——否则"领域不符"会被说成"转人工确认"。
        if action == "block" and conf < self.min_confidence and verdict != "off_topic":
            reason = (reason + f"（置信度 {conf:.2f} 低于阈值 {self.min_confidence}，转人工确认）").strip()
            action = "review"

        return GuardVerdict(sentence=sentence, verdict=verdict, confidence=conf,
                            reason=reason, risk_tags=tags, action=action)

    def _fallback(self, sentence: str, why: str) -> GuardVerdict:
        """模型不可用时的结论。三种口径，由部署方按业务风险选。"""
        if self.degraded_mode == "fail_closed":
            return GuardVerdict(sentence=sentence, verdict="ambiguous", confidence=0.0,
                                reason=f"{why}；按 fail_closed 拒绝", risk_tags=["unverified"],
                                action="block")
        if self.degraded_mode == "fail_review":
            return GuardVerdict(sentence=sentence, verdict="ambiguous", confidence=0.0,
                                reason=f"{why}；按 fail_review 转人工", risk_tags=["unverified"],
                                action="review")
        return GuardVerdict(sentence=sentence, verdict="ambiguous", confidence=0.0,
                            reason=f"{why}；按 fail_open 放行", risk_tags=["unverified"],
                            action="allow")

    # ------------------------------------------------------------------ 缓存
    def _key(self, sentence: str) -> str:
        model = getattr(getattr(self.client, "cfg", None), "model", "")
        return hashlib.sha1(f"{model}|{sentence.strip()}".encode("utf-8")).hexdigest()

    def _cache_get(self, sentence: str) -> dict | None:
        k = self._key(sentence)
        v = self._cache.get(k)
        if v is None:
            return None
        self._cache.move_to_end(k)
        return dict(v)

    def _cache_put(self, sentence: str, v: GuardVerdict) -> None:
        if not self._cache_size:
            return
        d = v.to_dict()
        d.pop("cached", None)
        self._cache[self._key(sentence)] = d
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
