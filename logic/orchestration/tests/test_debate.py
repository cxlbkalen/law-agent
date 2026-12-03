# -*- coding: utf-8 -*-
"""对抗辩论子系统的离线测试：不联网、不加载向量库、不花一分钱 API。

按手册的四类验收组织：

· 触发测试  —— 什么情况下允许辩、什么情况下必须不辩，且"没辩的原因"要说得出根由；
· 契约测试  —— 三个 Agent 的输出能被解析成固定结构，枚举写歪了会被归位而不是崩；
· 幻觉测试  —— 伪造 hit_id 的论点/攻击/争议点必须被三道闸分别拦掉，
               答案里编造的法条编号必须被出口终检改写（而不是删句）；
· 收敛测试  —— 合并、排序、截断、置信度降档、降级原因优先级，全部是可复算的纯函数。

外加一个架构约束测试：`orchestration.debate` 这个纯数据包不能拉起模型调用链。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]        # .../logic/orchestration
REPO = ROOT.parent                                 # .../logic
sys.path.insert(0, str(REPO))

os.environ.setdefault("LCA_OFFLINE", "1")
os.environ.setdefault("LCA_TRACE_DIR", tempfile.mkdtemp(prefix="lca-debate-traces-"))

from lca_core.config import build_settings                              # noqa: E402
from lca_core.llm import LLMError                                       # noqa: E402
from orchestration.debate import (                                      # noqa: E402
    Adjudication, Argument, Attack, Claim, DebateInput, DebateResult,
    DisputedPoint, Rebuttal, build_hit_refs, check_trigger, compute_confidence,
    converge, has_banned_phrase, merge_disputed_points,
    sanitize_answer_citations, verify_adjudication, verify_claim,
    verify_rebuttal)
from orchestration.debate.types import (                               # noqa: E402
    ADVOCATE_NO_VALID_CLAIM, FEW_ATTACKS, SKIP_BUDGET, SKIP_DISABLED,
    SKIP_FEW_HITS, SKIP_LATENCY, SKIP_RAG_DEGRADED, SKIP_TASK_TYPE,
    TOO_MANY_DROPPED, skipped_result)
from orchestration.debate.roles import (RoleError, Roles, parse_adjudication,  # noqa: E402
                                        parse_claim, parse_rebuttal,
                                        render_claim)
from orchestration.demo import DemoClient, DemoEngine                   # noqa: E402
from orchestration.graph import LegalAgent                              # noqa: E402
from orchestration.nodes import build_deps                              # noqa: E402
from orchestration.prompts import Prompts                               # noqa: E402
from retrieval import Hit, Retriever                                    # noqa: E402
from user_input import EntryPacket                                      # noqa: E402


# --------------------------------------------------------------------- 桩
def hits(n: int = 3) -> list[Hit]:
    return [Hit(title="中华人民共和国劳动法", article=f"第{50 + i}条",
                text=f"条文正文{i}", category="法律", validity="有效",
                score=0.9 - i * 0.05) for i in range(n)]


def hit_ids(n: int = 3) -> set[str]:
    return {h.id for h in build_hit_refs(hits(n))}


def claim(*cited: str) -> Claim:
    return Claim(position="存在劳动关系", confidence=0.9,
                 arguments=[Argument(text=f"论点{i}", cited_hit_id=c) for i, c in enumerate(cited)])


class FakeChatClient:
    """只回 content 的假模型：用来验证 parse 重试与不重试的分支。"""

    def __init__(self, contents):
        self.contents = list(contents)
        self.cfg = SimpleNamespace(model="fake")
        self.calls = 0

    def complete(self, messages, **kw):
        self.calls += 1
        item = self.contents[min(self.calls - 1, len(self.contents) - 1)]
        if isinstance(item, Exception):
            raise item
        return {"role": "assistant", "content": item, "_usage": {"total_tokens": 7}}


class FakeEntry:
    def run(self, req):
        return EntryPacket(session_id=req.session_id, turn_id=req.turn_id,
                           text=req.text, display_text=req.text,
                           guard={"blocked": False, "reply": "", "mode": "always",
                                  "risk_tags": []},
                           dedup={"status": "new"})


# ------------------------------------------------------------------ ① 触发
class TriggerTest(unittest.TestCase):
    """触发白名单是这套子系统唯一的开关，判错一次就等于全盘失效。"""

    def setUp(self):
        self.wl = ("争议焦点分析", "胜诉概率评估", "风险提示")

    def check(self, **kw):
        base = dict(enabled=True, task_type="争议焦点分析", whitelist=self.wl,
                    rag_degraded=False, hit_count=3, min_hits=2,
                    remaining_budget=20000, min_budget=6000,
                    remaining_ms=20000, min_ms=4000)
        base.update(kw)
        return check_trigger(**base)

    def test_whitelisted_task_triggers(self):
        for t in self.wl:
            self.assertTrue(self.check(task_type=t).ok, t)

    def test_general_task_never_triggers(self):
        # "怎么写起诉状"这类活儿辩不出东西，白跑三次模型
        for t in ("general", "", "文书起草", "程序指引"):
            tr = self.check(task_type=t)
            self.assertFalse(tr.ok)
            self.assertEqual(tr.reason, SKIP_TASK_TYPE)

    def test_disabled_wins_over_everything(self):
        tr = self.check(enabled=False, task_type="general", rag_degraded=True, hit_count=0)
        self.assertEqual(tr.reason, SKIP_DISABLED, "开关关掉时不该报出别的原因")

    def test_rag_degraded_blocks_debate(self):
        tr = self.check(rag_degraded=True, hit_count=5)
        self.assertEqual(tr.reason, SKIP_RAG_DEGRADED)

    def test_too_few_hits_blocks_debate(self):
        for n in (0, 1):
            self.assertEqual(self.check(hit_count=n).reason, SKIP_FEW_HITS)

    def test_budget_floor(self):
        self.assertEqual(self.check(remaining_budget=5999).reason, SKIP_BUDGET)
        self.assertTrue(self.check(remaining_budget=6000).ok)

    def test_reason_is_the_root_one(self):
        """同时不满足多条时，报最根本的那条，方便一线判断到底缺什么。"""
        self.assertEqual(self.check(rag_degraded=True, hit_count=0).reason,
                         SKIP_RAG_DEGRADED, "检索坏了就别再提命中数")
        self.assertEqual(self.check(hit_count=0, remaining_budget=0).reason,
                         SKIP_FEW_HITS, "没有命中时谈预算没意义")

    def test_latency_floor(self):
        """token 预算管钱，延迟预算管用户等多久。"""
        self.assertEqual(self.check(remaining_ms=3999).reason, SKIP_LATENCY)
        self.assertTrue(self.check(remaining_ms=4000).ok)
        self.assertTrue(self.check(remaining_ms=0, min_ms=0).ok, "min_ms=0 表示不限时间")

    def test_budget_reason_wins_over_latency(self):
        # 两种资源都不够时先说钱：钱不够是真没得商量，时间是能靠缩短流程救的
        tr = self.check(remaining_budget=0, remaining_ms=0)
        self.assertEqual(tr.reason, SKIP_BUDGET)

    def test_min_hits_zero_is_treated_as_one(self):
        # 配置写 0 不该让"零命中"也去辩论：一条依据都没有的互辩只会放大幻觉
        self.assertEqual(self.check(hit_count=0, min_hits=0).reason, SKIP_FEW_HITS)

    def test_trigger_is_usable_as_bool(self):
        self.assertTrue(bool(self.check()))
        self.assertFalse(bool(self.check(enabled=False)))


# ------------------------------------------------------------------ ② 契约
class ContractTest(unittest.TestCase):
    """三个角色的输出契约：能解析、字段齐、枚举合法、越界可识别。"""

    def test_parse_claim(self):
        c = parse_claim({"position": "构成劳动关系",
                         "arguments": [{"text": "按月计薪", "cited_hit_id": "H1",
                                        "requirement": "用工事实"},
                                       {"text": "  ", "cited_hit_id": "H2"},
                                       {"text": "接受管理", "cited_hit_id": ""}],
                         "confidence": 0.8})
        self.assertEqual(len(c.arguments), 2, "空白论点必须丢掉，不留空壳")
        self.assertEqual(c.arguments[1].text, "接受管理")
        self.assertAlmostEqual(c.confidence, 0.8)

    def test_claim_confidence_is_clamped(self):
        self.assertEqual(parse_claim({"arguments": [], "confidence": 7}).confidence, 1.0)
        self.assertEqual(parse_claim({"arguments": [], "confidence": "很高"}).confidence, 0.0)

    def test_parse_claim_rejects_non_object(self):
        with self.assertRaises(RoleError):
            parse_claim(["not", "a", "dict"])

    def test_parse_rebuttal_normalizes_enums(self):
        r = parse_rebuttal({"attacks": [
            {"attack_type": "仲裁时效问题", "target_argument_idx": 0,
             "reasoning": "已过一年", "severity": "致命", "cited_hit_id": "H2"},
            {"attack_type": "举证责任分配", "target_argument_idx": "x",
             "reasoning": "无社保记录", "severity": "特别严重"},
            {"attack_type": "事实矛盾", "target_argument_idx": 1,
             "reasoning": "", "severity": "重大"}]})
        self.assertEqual(r.count(), 2, "没有理由的攻击点不可用")
        self.assertEqual(r.attacks[0].attack_type, "时效")
        self.assertEqual(r.attacks[1].attack_type, "举证责任")
        self.assertEqual(r.attacks[1].severity, "重大", "写歪的严重度按重大处理")
        self.assertEqual(r.attacks[1].target_argument_idx, -1, "无法定位交给闸门丢，别瞎挂")

    def test_parse_rebuttal_accepts_bare_list(self):
        self.assertEqual(parse_rebuttal([{"reasoning": "x", "target_argument_idx": 0}]).count(), 1)

    def test_parse_adjudication(self):
        adj = parse_adjudication({
            "agreed_facts": ["双方存在用工关系", "无", "连续三个月未发工资"],
            "disputed_points": [{"description": "劳动关系性质", "advocate_view": "构成",
                                 "challenger_view": "劳务", "cited_hit_ids": ["H1"],
                                 "severity": "重大"}],
            "confidence": "很高", "unresolved": "是否离职"})
        self.assertEqual(adj.agreed_facts, ["双方存在用工关系", "连续三个月未发工资"],
                         "占位词（无/暂无）要从列表里剔掉")
        self.assertEqual(adj.confidence, "中", "非法档位按中处理：既不奖励也不惩罚")
        self.assertEqual(adj.unresolved, ["是否离职"], "单字符串要能包成列表")

    def test_no_confidence_to_challenger(self):
        """反 sycophancy 的第一条：反方看不到正方自评。"""
        text = render_claim(claim("H1", "H2"))
        self.assertIn("论点", text)
        self.assertNotIn("0.9", text)
        self.assertNotIn("confidence", text)

    def test_retry_once_on_schema_error(self):
        s = build_settings()
        s.debate_retry_once_on_schema_error = True
        client = FakeChatClient(["这不是 JSON", '{"position":"p","arguments":[]}'])
        roles = Roles(client, Prompts(), s)
        out = roles.advocate("问题", build_hit_refs(hits()), "")
        self.assertTrue(out.ok, out.error)
        self.assertEqual(out.retries, 1)
        self.assertEqual(client.calls, 2)

    def test_no_retry_when_retry_disabled(self):
        s = build_settings()
        s.debate_retry_once_on_schema_error = False
        client = FakeChatClient(["坏输出", "好输出"])
        out = Roles(client, Prompts(), s).advocate("问题", build_hit_refs(hits()), "")
        self.assertFalse(out.ok)
        self.assertEqual(client.calls, 1)

    def test_llm_error_is_not_retried(self):
        """401 重试一百次还是 401，直接把原因交给上层降级。"""
        client = FakeChatClient([LLMError("鉴权失败")])
        out = Roles(client, Prompts(), build_settings()).advocate(
            "问题", build_hit_refs(hits()), "")
        self.assertFalse(out.ok)
        self.assertEqual(client.calls, 1)
        self.assertIn("鉴权失败", out.error)

    def test_missing_client_degrades_without_raising(self):
        out = Roles(None, Prompts(), build_settings()).advocate("问题", [], "")
        self.assertFalse(out.ok)
        self.assertIn("没有可用模型", out.error)


# ------------------------------------------------------------------ ③ 幻觉
class CitationGateTest(unittest.TestCase):
    """三道闸。每一条伪造引用都必须在这里停下，不能流到下一个 Agent。"""

    def test_claim_with_fake_hit_is_dropped(self):
        c, dropped = verify_claim(claim("H1", "H9", "H2"), hit_ids(3))
        self.assertEqual(len(c.arguments), 2)
        self.assertEqual(dropped, 1)
        self.assertEqual([a.cited_hit_id for a in c.arguments], ["H1", "H2"])

    def test_claim_without_any_citation_is_dropped(self):
        c, dropped = verify_claim(claim("", "H1"), hit_ids(3))
        self.assertEqual(dropped, 1, "空引用等于无据，和伪造引用一样处理")

    def test_claim_all_dropped_leaves_empty(self):
        c, dropped = verify_claim(claim("H7", "H8"), hit_ids(3))
        self.assertTrue(c.empty)
        self.assertEqual(dropped, 2)

    def test_fatal_attack_needs_verifiable_citation(self):
        """不可信的致命攻击比没有更危险：用户会照着它改方案。"""
        r = Rebuttal(attacks=[
            Attack(reasoning="已过时效", severity="致命", cited_hit_id="H8",
                   target_argument_idx=0),
            Attack(reasoning="要件缺失", severity="重大", cited_hit_id="",
                   target_argument_idx=1),
        ])
        kept, dropped = verify_rebuttal(r, hit_ids(3), n_arguments=2)
        self.assertEqual(dropped, 2)
        self.assertEqual(kept.count(), 0)

    def test_minor_attack_kept_but_marked_unverified(self):
        r = Rebuttal(attacks=[
            Attack(reasoning="表述不够严谨", severity="轻微", cited_hit_id="",
                   target_argument_idx=0),
            Attack(reasoning="时效起算有争议", severity="重大", cited_hit_id="H2",
                   target_argument_idx=1)])
        kept, dropped = verify_rebuttal(r, hit_ids(3), n_arguments=2)
        self.assertEqual(dropped, 0)
        self.assertFalse(kept.attacks[0].verified, "无据的轻微攻击保留但要标明未核实")
        self.assertTrue(kept.attacks[1].verified)

    def test_attack_pointing_out_of_range_is_dropped(self):
        r = Rebuttal(attacks=[Attack(reasoning="打空气", severity="轻微",
                                     cited_hit_id="H1", target_argument_idx=5)])
        kept, dropped = verify_rebuttal(r, hit_ids(3), n_arguments=2)
        self.assertEqual((kept.count(), dropped), (0, 1),
                         "指向不存在的论点会骗过裁判，必须丢")

    def test_disputed_point_needs_shared_hit(self):
        adj = Adjudication(disputed_points=[
            DisputedPoint(description="有据的争点", cited_hit_ids=["H1"]),
            DisputedPoint(description="凭空造的争点", cited_hit_ids=["H9"]),
            DisputedPoint(description="没写依据的争点", cited_hit_ids=[])])
        kept, dropped = verify_adjudication(adj, hit_ids(3))
        self.assertEqual([p.description for p in kept.disputed_points], ["有据的争点"])
        self.assertEqual(dropped, 2)

    def test_banned_phrase_is_caught(self):
        s = build_settings()
        adj = Adjudication(agreed_facts=["双方存在用工关系"],
                           disputed_points=[DisputedPoint(description="胜诉率约七成")])
        self.assertEqual(has_banned_phrase(adj, s.debate_banned_phrases), "胜诉率")
        clean = Adjudication(disputed_points=[DisputedPoint(description="时效起算点")])
        self.assertEqual(has_banned_phrase(clean, s.debate_banned_phrases), "")

    def test_banned_phrase_scans_views_too(self):
        adj = Adjudication(disputed_points=[
            DisputedPoint(description="劳动关系", challenger_view="大概率会赢")])
        self.assertEqual(has_banned_phrase(adj, ["大概率会赢"]), "大概率会赢")

    # -- 出口终检 ------------------------------------------------------
    def test_answer_citation_outside_hits_is_rewritten(self):
        answer = "依据《中华人民共和国劳动合同法》第八十五条，应加付赔偿金。"
        out, changed = sanitize_answer_citations(answer, hits(3))
        self.assertEqual(changed, 1)
        self.assertNotIn("第八十五条", out)
        # 替换成自然中文短语，绝不向用户吐方括号占位符
        self.assertIn("一般性法律规则", out)
        self.assertNotIn("〔", out)
        self.assertIn("精确核对", out)
        self.assertIn("咨询执业律师", out)
        self.assertIn("应加付赔偿金", out, "只换引用，不删整句")

    def test_no_rewrite_keeps_answer_untouched(self):
        html = "依据《中华人民共和国劳动法》第五十条，工资应按月支付。"
        out, changed = sanitize_answer_citations(html, hits(3))
        self.assertEqual(changed, 0)
        self.assertEqual(out, html, "零改写时不追加任何说明段")

    def test_arabic_and_chinese_numbers_both_map(self):
        for art in ("第50条", "第五十条"):
            out, changed = sanitize_answer_citations(f"《中华人民共和国劳动法》{art}", hits(3))
            self.assertEqual(changed, 0, art)

    def test_untouched_text_without_citation(self):
        text = "建议先固定劳动关系证据，再申请仲裁。"
        self.assertEqual(sanitize_answer_citations(text, hits(3)), (text, 0))


# ------------------------------------------------------------------ ④ 收敛
class ConvergeTest(unittest.TestCase):
    """裁决交给代码：合并、排序、截断、降档，全部可复算。"""

    def test_merge_dedups_by_description(self):
        merged, dropped = merge_disputed_points([
            DisputedPoint(description="劳动关系性质是否成立", cited_hit_ids=["H1"],
                          advocate_view="构成", severity="重大"),
            DisputedPoint(description="劳动关系性质是否成立！", cited_hit_ids=["H2"],
                          challenger_view="劳务", severity="致命")])
        self.assertEqual(len(merged), 1)
        self.assertEqual(dropped, 0)
        self.assertEqual(merged[0].severity, "致命", "同一争点取最严重的档")
        self.assertEqual(merged[0].cited_hit_ids, ["H1", "H2"], "引用取并集")

    def test_merge_sorts_by_severity(self):
        merged, _ = merge_disputed_points([
            DisputedPoint(description="轻微问题", severity="轻微"),
            DisputedPoint(description="致命问题", severity="致命"),
            DisputedPoint(description="重大问题", severity="重大")])
        self.assertEqual([p.severity for p in merged], ["致命", "重大", "轻微"])

    def test_merge_truncates_and_reports_overflow(self):
        pts = [DisputedPoint(description=f"争点{i}", severity="重大") for i in range(8)]
        merged, dropped = merge_disputed_points(pts, max_points=5)
        self.assertEqual(len(merged), 5)
        self.assertEqual(dropped, 3, "截断条数必须往上抛，用户有权知道还有几条")

    def test_confidence_drops_one_step_per_fatal_point(self):
        s = build_settings()
        fatal = [DisputedPoint(description="时效", severity="致命")]
        self.assertEqual(compute_confidence("高", fatal, dropped_attacks=0,
                                            max_dropped=2, valid_arguments=3), "中")
        self.assertEqual(compute_confidence("高", [], dropped_attacks=0,
                                            max_dropped=2, valid_arguments=3), "高")

    def test_confidence_drops_on_dropped_attacks(self):
        self.assertEqual(compute_confidence("高", [], dropped_attacks=3,
                                            max_dropped=2, valid_arguments=3), "中")

    def test_confidence_drops_on_single_argument(self):
        self.assertEqual(compute_confidence("高", [], dropped_attacks=0,
                                            max_dropped=2, valid_arguments=1), "中")

    def test_confidence_floor_is_low(self):
        fatal = [DisputedPoint(description="时效", severity="致命")]
        self.assertEqual(compute_confidence("中", fatal, dropped_attacks=9,
                                            max_dropped=2, valid_arguments=0), "低",
                         "三档到底就不再降，不能降到不存在的档位")

    def test_confident_model_cannot_escape_low(self):
        """模型自报"高"也压不住事实：这才是"裁决交给代码"的意思。"""
        fatal = [DisputedPoint(description="时效", severity="致命")]
        self.assertEqual(compute_confidence("高", fatal, dropped_attacks=5,
                                            max_dropped=2, valid_arguments=0), "低")

    def test_degrade_reason_priority(self):
        s = build_settings()
        # 没论据 > 没裁判：正方全被闸门丢掉时，说"裁判没出结果"会误导排查方向
        r = converge(claim=None, rebuttal=None, adjudication=None, settings=s)
        self.assertTrue(r.degraded)
        self.assertEqual(r.degrade_reason, ADVOCATE_NO_VALID_CLAIM)

        r2 = converge(claim=claim("H1"), rebuttal=Rebuttal(), adjudication=None,
                      settings=s, judge_failed_reason="judge: 超时")
        self.assertEqual(r2.degrade_reason, "judge: 超时")

    def test_too_many_dropped_attacks_degrades(self):
        s = build_settings()
        r = converge(claim=claim("H1", "H2"), rebuttal=Rebuttal(),
                     adjudication=Adjudication(disputed_points=[
                         DisputedPoint(description="争点", cited_hit_ids=["H1"])]),
                     settings=s, dropped_attacks=s.debate_max_dropped_attacks + 1)
        self.assertTrue(r.degraded)
        self.assertEqual(r.degrade_reason, TOO_MANY_DROPPED)

    def test_few_attacks_degrades_but_still_returns_map(self):
        s = build_settings()
        r = converge(claim=claim("H1", "H2"),
                     rebuttal=Rebuttal(attacks=[Attack(reasoning="一处", severity="轻微")]),
                     adjudication=Adjudication(disputed_points=[
                         DisputedPoint(description="争点", cited_hit_ids=["H1"])]),
                     settings=s)
        self.assertTrue(r.degraded)
        self.assertEqual(r.degrade_reason, FEW_ATTACKS)
        self.assertTrue(r.has_map, "降级不等于没有产出，争议地图该给还是要给")

    def test_overflow_written_into_unresolved(self):
        s = build_settings()
        pts = [DisputedPoint(description=f"争点{i}", cited_hit_ids=["H1"],
                             severity="重大") for i in range(s.debate_max_disputed_points + 2)]
        r = converge(claim=claim("H1", "H2"),
                     rebuttal=Rebuttal(attacks=[Attack(reasoning=f"a{i}", severity="重大",
                                                       cited_hit_id="H1")
                                                for i in range(3)]),
                     adjudication=Adjudication(disputed_points=pts), settings=s)
        self.assertEqual(len(r.adjudication.disputed_points), s.debate_max_disputed_points)
        self.assertTrue(any("数量上限" in u for u in r.adjudication.unresolved))

    def test_skipped_result_is_not_a_debate(self):
        r = skipped_result(SKIP_FEW_HITS)
        self.assertFalse(r.ok)
        self.assertTrue(r.degraded)
        self.assertFalse(r.has_map)
        self.assertIn("未触发", r.brief())

    def test_brief_never_mentions_win_rate(self):
        s = build_settings()
        r = converge(claim=claim("H1", "H2"), rebuttal=Rebuttal(), adjudication=None,
                     settings=s)
        text = r.brief()
        for word in s.debate_banned_phrases:
            self.assertNotIn(word, text)


# ------------------------------------------------------------------ ⑤ 端到端
class EndToEndTest(unittest.TestCase):
    """用 demo 假模型把整条链跑通：这是"没有 golden set 就不上线"之外的最低门槛。"""

    def agent(self, client):
        s = build_settings()
        s.memory_dir = Path(tempfile.mkdtemp())
        # 端到端辩论必须走完整链：单场景直答不规划、不产生 task_type，
        # 辩论根本不会触发，这条用例就等于什么都没验
        s.solo_route = False
        return LegalAgent(deps=build_deps(settings=s, client=client, entry=FakeEntry(),
                                          retriever=Retriever(DemoEngine()), max_rounds=3))

    def run_debate_demo(self):
        client = DemoClient(debate=True)
        out = self.agent(client).run("公司拖欠我三个月工资，能认定劳动关系吗",
                                     session_id="debate")
        return client, out

    def test_debate_actually_runs(self):
        client, out = self.run_debate_demo()
        self.assertIsNotNone(out.debate, "争议评估类任务必须走辩论分支")
        self.assertTrue(out.debate.ok, out.debate.degrade_reason)
        self.assertEqual(client.debate_calls, ["advocate", "challenger", "judge"],
                         "三个角色各一次，顺序固定，不多轮")
        self.assertTrue(out.stats.debate_ran)
        self.assertFalse(out.stats.debate_degraded)

    def test_result_carries_trace_span(self):
        _, out = self.run_debate_demo()
        self.assertTrue(out.debate.span_id, "span_id 要能反查整段辩论")

    def test_three_gates_each_dropped_something(self):
        _, out = self.run_debate_demo()
        d = out.debate
        self.assertEqual(d.dropped_arguments, 1, "正方第三条挂了不存在的 H9")
        self.assertEqual(d.dropped_attacks, 1, "反方那条致命攻击挂了伪造的 H8")
        self.assertEqual(len(d.adjudication.disputed_points), 2, "裁判第三条挂了 H7 被剔")

    def test_dropped_fatal_attack_never_reaches_judge(self):
        _, out = self.run_debate_demo()
        for a in out.debate.rebuttal.attacks:
            self.assertNotEqual(a.cited_hit_id, "H8")
            if a.severity in ("致命", "重大"):
                self.assertTrue(a.verified, "留下的强攻击必须条条可核")

    def test_confidence_computed_not_claimed(self):
        """裁判自报「中」，有一条致命争点 → 落到「低」。"""
        _, out = self.run_debate_demo()
        self.assertEqual(out.debate.adjudication.confidence, "中")
        self.assertEqual(out.debate.confidence, "低")

    def test_answer_has_no_fabricated_article(self):
        _, out = self.run_debate_demo()
        self.assertNotIn("第八十五条", out.answer)
        self.assertIn("一般性法律规则", out.answer)
        self.assertNotIn("条文出处未核实", out.answer, "不吐旧占位符")
        self.assertIn("咨询执业律师", out.answer, "末尾说明段保留咨询律师建议")
        self.assertIn("citation_fixed:1", out.flags)

    def test_answer_declares_confidence_is_not_win_rate(self):
        _, out = self.run_debate_demo()
        self.assertIn("不代表胜诉可能", out.answer)
        for word in build_settings().debate_banned_phrases:
            self.assertNotIn(word, out.answer)

    def test_general_task_skips_debate(self):
        client = DemoClient(debate=False)
        out = self.agent(client).run("怎么写劳动仲裁申请书", session_id="nodebate")
        self.assertIsNone(out.debate)
        self.assertFalse(out.stats.debate_ran)
        self.assertEqual(client.debate_calls, [], "非白名单任务不许调辩论的模型")

    def test_to_dict_is_serializable(self):
        _, out = self.run_debate_demo()
        blob = json.dumps(out.to_dict(), ensure_ascii=False)
        self.assertIn("debate", blob)
        self.assertIn("disputed_points", blob)


# ------------------------------------------------------------------ ⑥ 架构
class BoundaryTest(unittest.TestCase):
    """层间约束：纯数据包不能顺手拉起整条模型调用链。"""

    def test_debate_package_does_not_import_roles(self):
        """包初始化不许把 roles/graph 拉进来。

        注意不能拿 sys.modules 来判：`orchestration/__init__` 会装图，
        父包一初始化就把整条链带起来了（这是有意的——用编排层本来就要跑图）。
        要守的是"这个包的 __init__ 自己不 import"这一条，所以看源码。
        """
        src = (ROOT / "debate" / "__init__.py").read_text(encoding="utf-8")
        imports = [ln for ln in src.splitlines()
                   if ln.lstrip().startswith(("import ", "from "))]
        body = "\n".join(imports)
        for forbidden in ("from .roles", "from .graph", ". import roles",
                          ". import graph", "lca_core.llm"):
            self.assertNotIn(forbidden, body, f"debate/__init__.py 的 import 语句里不能有 {forbidden}")

    def test_converge_and_citations_have_no_io(self):
        for mod in ("debate/converge.py", "debate/citations.py", "debate/trigger.py"):
            src = (ROOT / mod).read_text(encoding="utf-8")
            for forbidden in ("import requests", "lca_core.llm", "import httpx",
                              "open(", "Path("):
                self.assertNotIn(forbidden, src, f"{mod} 不能有 IO：{forbidden}")


# ------------------------------------------------------------------ ⑦ 门槛
class GoldenSetTest(unittest.TestCase):
    """手册写的上线门槛：golden set 规则层不达标，就不保留这个分支。"""

    def test_rule_layer_meets_gate(self):
        import contextlib
        import io as _io
        from evals.run_debate_eval import eval_rules, load_rows

        rows = load_rows()
        self.assertGreaterEqual(len(rows), 50, "手册要求 50–100 条")
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = eval_rules(rows, min_pass=0.95)
        self.assertEqual(code, 0, buf.getvalue())

    def test_golden_set_covers_every_branch(self):
        from evals.run_debate_eval import load_rows
        reasons = {r.get("expect_reason") for r in load_rows() if r.get("expect_reason")}
        self.assertEqual(reasons, {"task_type_not_whitelisted", "few_hits",
                                   "rag_degraded", "budget_exceeded", "disabled",
                                   "latency_exhausted"},
                         "六种不辩的原因都要有样本，否则降级分支等于没测")

    def test_every_hit_in_golden_set_exists(self):
        from evals.run_debate_eval import LAW, load_rows
        for r in load_rows():
            for k in r.get("hits") or []:
                self.assertIn(k, LAW, f"{r['id']} 引了池里没有的 {k}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
