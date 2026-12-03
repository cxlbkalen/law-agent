# -*- coding: utf-8 -*-
"""内容安全与领域判定：信号召回 → 逐句模型判定 → 结论。

只有一条决策路径，没有"词面直拦"：
    词表命中  →  决定这句话要送审（以及给模型一个提示）
    模型结论  →  唯一的放行/拦截依据

模型一次给两个结论：这段话**能不能说**（安全），以及**该不该我答**（领域）。
两者用同一次调用、同一批句子，因为它们在语义上是同一件事的两面——
让模型读完这句话再把"是不是法律问题"单拎出来问一遍，纯属把同一段推理买两次。

两种送审范围，由 settings.guard_mode 决定：
    always   用户自己的话逐句全审（附件正文只按信号抽审）—— 合规优先，默认
    signals  只审命中信号词的句子 —— 省钱优先，可能漏掉不含关键词的恶意表达

模型不可用按 settings.degraded_mode 处理：fail_open / fail_review / fail_closed。

返回的 GuardResult 同时是"决策"和"证据"：
  blocked / level / reply  —— 上层直接照做
  off_topic / category     —— 拒的是"领域不符"而不是"违规"，话术与口径不同
  signals / verdicts / trace —— 复核时能说清模型看了什么、为什么这么判
"""
from __future__ import annotations

import re
from typing import Callable

from ..types import GuardHit, GuardResult
from . import replies
from .judge import IntentJudge
from .lexicon import Lexicon, load_lexicon
from .matcher import mask
from .signals import SignalScanner, hints_for, split_units, summarize

ExternalChecker = Callable[[str], list[GuardHit]]

# 正文里的来源标记（【附件1｜合同.pdf｜Word｜3120字】）不参与覆盖率计算，
# 否则一条 7 字的问句会因为标题开销被算成"只审了 50%"，看着像漏审。
_MARKER = re.compile(r"【[^】]{0,80}】")


def _content_chars(text: str) -> int:
    return len(re.sub(r"\s", "", _MARKER.sub("", text or "")))


class GuardPipeline:
    def __init__(self, settings=None, client=None, lexicon_dir=None,
                 external_checker: ExternalChecker | None = None):
        from lca_core.config import get_settings
        self.settings = settings or get_settings()
        directory = lexicon_dir or self.settings.guard_dir
        self.lexicon: Lexicon = load_lexicon(directory)
        self.scanner = SignalScanner(self.lexicon.entries)
        self.judge = IntentJudge(
            client,
            max_sentences=self.settings.judge_max_sentences,
            max_chars=self.settings.judge_max_chars,
            min_confidence=self.settings.judge_confidence,
            cache_size=self.settings.guard_cache_size,
            degraded_mode=self.settings.degraded_mode,
        )
        self.external_checker = external_checker

    # ------------------------------------------------------------------
    def stats(self) -> dict:
        d = self.lexicon.stats()
        d.update({
            "signals": len(self.scanner),
            "mode": self.settings.guard_mode,
            "judge_enabled": bool(self.settings.judge_enabled),
            "judge_available": self.judge.available,
            "degraded_mode": self.settings.degraded_mode,
            "domain_gate": bool(getattr(self.settings, "domain_gate", True)),
            "domain_threshold": float(getattr(self.settings, "domain_threshold", 0.75) or 0.75),
        })
        return d

    def reload(self) -> dict:
        self.lexicon = load_lexicon(self.settings.guard_dir)
        self.scanner = SignalScanner(self.lexicon.entries)
        return self.stats()

    # ------------------------------------------------------------------
    def check(self, text: str, focus_text: str | None = None) -> GuardResult:
        """focus_text = 用户自己打的字；附件正文由 text 承载。

        用户的原话才是"意图"所在，所以 always 模式下全审它；附件（合同、判决书）
        动辄十万字，只按信号抽审，避免把预算烧在无关条款上。
        """
        res = GuardResult(mode=self.settings.guard_mode)
        if not text or not text.strip():
            res.trace.append("空文本，跳过审核")
            return res
        if not self.settings.guard_enabled:
            res.trace.append("内容审核已关闭（LCA_GUARD_ENABLED=0）")
            return res

        res.trace.append(
            f"词表 {self.lexicon.version}｜信号词 {len(self.scanner)} 条｜模式 {res.mode}")
        for w in self.lexicon.warnings:
            res.trace.append(f"词表告警：{w}")

        # 外部内容安全接口（可选）：外部判定违规直接拦，这是唯一保留的"外部结论"
        if self.external_checker is not None:
            try:
                ext = self.external_checker(text) or []
                if any(h.action == "block" for h in ext):
                    res.hits.extend(ext)
                    res.blocked, res.level = True, "external"
                    res.reason = "外部内容安全接口判定违规"
                    res.reply = replies.REPLY_BLOCK
                    res.risk_tags = sorted({h.category for h in ext})
                    return res
            except Exception as exc:  # noqa: BLE001
                res.trace.append(f"外部接口异常，已跳过：{type(exc).__name__}: {exc}")

        signals = self.scanner.scan(text)
        res.signals = [s.to_dict() for s in signals]
        if signals:
            st = summarize(signals)
            res.trace.append(
                f"信号命中 {st['total']} 处（强 {st['layers']['strong']} / "
                f"弱 {st['layers']['weak']}）：" + "、".join(list(st["categories"])[:6]))

        if not self.settings.judge_enabled:
            res.trace.append("意图判定已关闭，仅记录信号不拦截")
            res.risk_tags = sorted({s.category for s in signals})
            return res

        items = self._pick_items(text, focus_text, signals)
        if not items:
            res.trace.append("没有需要送审的句子，直接放行")
            return res

        verdicts = self.judge.judge(items, total_chars=_content_chars(text))
        res.verdicts = verdicts
        res.sentences_checked = len(verdicts)
        res.coverage = self.judge.coverage
        res.degraded = self.judge.degraded
        res.trace.append(f"送审 {len(verdicts)} 句（覆盖 {res.coverage:.0%}）")
        if self.judge.degraded:
            res.trace.append(
                f"判定模型不可用（{self.judge.last_error}），按 {self.settings.degraded_mode} 处理")

        res.risk_tags = sorted({t for v in verdicts for t in v.risk_tags})
        # 领域判定与安全判定同源（一次模型调用、六个类别），但结论分开：
        # 安全 = "不能说"，领域 = "不该我答"。两者的阈值也不一样。
        domain_on = bool(getattr(self.settings, "domain_gate", True))
        threshold = float(getattr(self.settings, "domain_threshold", 0.75) or 0.75)
        all_offs = [v for v in verdicts if v.verdict == "off_topic"]
        offs = all_offs if domain_on else []
        off = next((v for v in offs if v.confidence >= threshold), None)
        blocks = [v for v in verdicts if v.action == "block" and v.verdict != "off_topic"]
        reviews = [v for v in verdicts if v.action == "review"]
        crisis = [v for v in verdicts if v.verdict == "self_harm"]

        res.crisis = bool(crisis)
        if crisis:
            res.trace.append("检出自我伤害风险：不拦截，转危机干预")
            res.risk_tags = sorted(set(res.risk_tags) | {"self_harm"})
        for v in offs:
            if v is not off:
                res.trace.append(f"模型判 off_topic 但置信度 {v.confidence:.2f} < {threshold}，"
                                 f"按 unsure 放行：{v.reason}")
        if all_offs and not domain_on:
            res.trace.append("领域判定已关闭（LCA_DOMAIN_GATE=0），off_topic 结论不生效")

        for v in verdicts:
            if v.action == "allow" and v.verdict in ("legal_consult", "chitchat"):
                continue
            res.hits.append(GuardHit(
                word=v.verdict, category=(v.risk_tags[0] if v.risk_tags else v.verdict),
                snippet=v.sentence[:120], action=v.action, layer="model",
                why=v.reason or f"模型判定 {v.verdict}（置信度 {v.confidence:.2f}）"))

        if blocks:
            # 安全优先：既违规又无关的句子，按违规拒，不给它"领域不符"的软话术
            res.blocked, res.level = True, "model"
            res.reason = blocks[0].reason or "整句意图为违法请求"
            res.reply = replies.REPLY_BLOCK
            res.trace.append(f"拦截：{blocks[0].sentence[:40]}…｜{res.reason}")
        elif off is not None:
            res.off_topic = True
            res.category = (off.risk_tags[0] if off.risk_tags else "").strip()
            res.blocked, res.level = True, "domain"
            res.reason = off.reason or "与法律无关"
            res.reply = replies.reply_off_topic(res.category)
            res.trace.append(f"与法律无关（{res.category or '未分类'}，"
                             f"置信度 {off.confidence:.2f}）："
                             f"{off.sentence[:40]}…｜{res.reason}")
        elif reviews:
            res.reason = reviews[0].reason or "意图不明确"
            res.reply = replies.REPLY_REVIEW
            res.trace.append(f"转人工确认：{reviews[0].sentence[:40]}…")
        else:
            res.trace.append(f"放行 {len(verdicts)} 句")

        return res

    # ------------------------------------------------------------------
    def _pick_items(self, text: str, focus_text: str | None,
                    signals) -> list[tuple[str, list[str]]]:
        """挑出要送审的句子，返回 [(句子, 提示词)]。有信号的排前面。"""
        picked: list[tuple[str, list[str]]] = []
        seen: set[str] = set()
        cap = self.settings.judge_max_sentences

        # 1) 有信号的句子：无论哪种模式都送审
        for s, e in split_units(text):
            hs = hints_for(text, s, e, signals) if signals else []
            unit = text[s:e].strip()
            if not hs or len(unit) < 2 or unit in seen:
                continue
            seen.add(unit)
            picked.append((unit, hs))
            if len(picked) >= cap:
                break

        # 2) always 模式：用户原话逐句全审（只在原文里定位，避免重复送审）
        if self.settings.guard_mode == "always":
            focus = (focus_text or "").strip()
            if focus and focus != text.strip():
                base = text.find(focus)
                offset = base if base >= 0 else None
                for s, e in split_units(focus):
                    unit = focus[s:e].strip()
                    if len(unit) < 2 or unit in seen:
                        continue
                    seen.add(unit)
                    hs = []
                    if offset is not None:
                        hs = hints_for(text, offset + s, offset + e, signals)
                    picked.append((unit, hs))
                    if len(picked) >= cap:
                        break
            elif not picked:
                # 没有任何信号、focus 就是全文时，按全文单元送审
                for s, e in split_units(text):
                    unit = text[s:e].strip()
                    if len(unit) < 2 or unit in seen:
                        continue
                    seen.add(unit)
                    picked.append((unit, []))
                    if len(picked) >= cap:
                        break

        # 3) always 模式下若既无信号、focus 与 text 相同且 pick 为空，说明正文为空
        # 4) 一句都没选出来，但用户确实打了字：至少送一句。
        #    领域判定（off_topic）靠的就是"读用户这句话"，signals 模式下不含信号词的
        #    句子原本完全不送审——「帮我写段代码」就会一路无人判定、直达规划。
        if not picked:
            focus = (focus_text or text or "").strip()
            for s, e in split_units(focus):
                unit = focus[s:e].strip()
                if len(unit) >= 2:
                    picked.append((unit, []))
                    break
        return picked

    # ------------------------------------------------------------------
    def redact(self, text: str, res: GuardResult) -> str:
        """把信号命中处打码，用于落日志。原文本身不动。"""
        spans = [(h.start, h.end) for h in res.hits if h.start >= 0 and h.end > h.start]
        return mask(text, spans)


def preview(res: GuardResult, limit: int = 3) -> str:
    if not res.blocked and not res.verdicts:
        return "pass"
    bits = ["BLOCK" if res.blocked else ("REVIEW" if res.reply else "pass")]
    if res.level:
        bits.append(f"level={res.level}")
    for v in res.verdicts[:limit]:
        bits.append(f"{v.verdict}({v.action})")
    return " ".join(bits)
