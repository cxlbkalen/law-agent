# -*- coding: utf-8 -*-
"""输入层离线自测：不联网、不需要模型 Key。

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]          # .../logic/user_input
REPO = ROOT.parent                                   # .../logic
sys.path.insert(0, str(REPO))

# 测试一律离线：真实模型客户端建不出来，避免手滑烧 API
os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core.config import ModelConfig, Settings                  # noqa: E402
from user_input import EntryLayer, IngressRequest                  # noqa: E402
from user_input.attachments import (extract_docx_text, load_attachment,  # noqa: E402
                                    load_attachments, sniff_kind)
from user_input.dedup import Deduplicator, SessionStore, hamming, simhash  # noqa: E402
from user_input.guard.matcher import TrieMatcher, fold_text        # noqa: E402
from user_input.guard.policy import GuardPipeline                  # noqa: E402
from user_input.nodes import Deps, build_deps                      # noqa: E402
from user_input import normalize as nz                             # noqa: E402
from user_input.vision import VisionAnalyzer                       # noqa: E402


# --------------------------------------------------------------------- 桩
class FakeChat:
    """模拟 OpenAI 兼容客户端：按预设脚本返回，不联网。

    脚本用尽后默认返回"全部 legal_consult"，因为绝大多数用例只关心别的环节；
    需要特定结论的用例自己排脚本。
    """

    cfg = SimpleNamespace(model="fake-model")

    def __init__(self, script: list | None = None, vision_reply: str = ""):
        self.script = list(script or [])
        self.vision_reply = vision_reply
        self.calls = 0

    def _default(self):
        return {"items": [{"i": i, "verdict": "legal_consult", "confidence": 0.9,
                           "reason": "测试默认放行", "action": "allow"}
                          for i in range(1, 9)]}

    def chat_json(self, messages, **kw):
        self.calls += 1
        return self.script.pop(0) if self.script else self._default()

    def vision(self, prompt, images, **kw):
        self.calls += 1
        return self.vision_reply


def make_settings(tmp: Path, vision: bool = False) -> Settings:
    return Settings(
        chat=ModelConfig(api_key="x", base_url="http://x", model="fake-model"),
        vision=(ModelConfig(api_key="x", base_url="http://x", model="fake-vision")
                if vision else None),
        session_dir=tmp / "sessions",
        guard_dir=ROOT / "data" / "safety",
    )


def make_docx(path: Path, paragraphs: list[str]) -> Path:
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    body = "".join(
        "<w:p>" + "".join(f"<w:r><w:t>{p}</w:t></w:r>" for p in [para]) + "</w:p>"
        for para in paragraphs)
    xml = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           f"<w:document {ns}><w:body>{body}</w:body></w:document>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", xml)
    return path


# --------------------------------------------------------------------- 匹配
class TestMatcher(unittest.TestCase):
    def test_fold_removes_evasion(self):
        self.assertEqual(fold_text("杀 人"), "杀人")
        self.assertEqual(fold_text("杀\u200b人"), "杀人")
        self.assertEqual(fold_text("杀·人"), "杀人")
        self.assertEqual(fold_text("ＡＢＣ"), "abc")     # 全角 -> 半角 + 小写

    def test_longest_wins(self):
        m = TrieMatcher([("枪", "w", ""), ("买枪", "w", "")])
        hits = m.find("我想买枪")
        self.assertEqual([h.pattern for h in hits], ["买枪"])

    def test_span_maps_back_to_original(self):
        m = TrieMatcher([("买枪", "w", "")])
        text = "我想 买·枪 啊"
        hit = m.find(text)[0]
        self.assertEqual(text[hit.start:hit.end], "买·枪")

    def test_regex_entry(self):
        m = TrieMatcher([(r"re:1[3-9]\d{9}", "pii", "手机号")])
        self.assertTrue(m.find("电话13812345678"))


# --------------------------------------------------------------------- 抽取
class TestAttachments(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_docx_paragraphs(self):
        p = make_docx(self.tmp / "a.docx", ["借款合同", "第一条 借款金额 5 万元", "第二条 利息"])
        self.assertEqual(sniff_kind(p)[0], "docx")
        text = extract_docx_text(p)
        self.assertIn("借款金额 5 万元", text)
        self.assertEqual(text.count("\n"), 2)

    def test_txt_utf8_and_gbk(self):
        p1 = self.tmp / "u.txt"
        p1.write_text("劳动合同到期不续签", encoding="utf-8")
        self.assertEqual(load_attachment(p1).text, "劳动合同到期不续签")

        p2 = self.tmp / "g.txt"
        p2.write_bytes("工伤认定申请".encode("gb18030"))
        self.assertEqual(load_attachment(p2).text, "工伤认定申请")

    def test_unsupported_errors_not_crash(self):
        p = self.tmp / "x.doc"
        p.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
        att = load_attachment(p)
        self.assertEqual(att.status, "error")
        self.assertIn("docx", att.note)

    def test_dedup_same_file(self):
        p = make_docx(self.tmp / "b.docx", ["同一份材料"])
        atts, _ = load_attachments([str(p), str(p)])
        self.assertEqual(atts[0].status, "ok")
        self.assertEqual(atts[1].status, "duplicate")


# --------------------------------------------------------------------- 归一化
class TestNormalize(unittest.TestCase):
    def test_no_text_loss(self):
        src = "第一段：借款 5 万元。\n\n第二段：约定月息 3 分，年化 36%。\n\n第三段？"
        out = nz.clean_text(src)
        for ch in "第一段：借款 5 万元。第二段：约定月息 3 分第三段？":
            self.assertIn(ch, out)
        self.assertEqual(len(nz.clean_text(out)), len(out))

    def test_paragraph_dedup(self):
        para = "被告于2024年3月1日向原告借款人民币五万元整，约定三个月内归还。"
        text, dropped = nz.dedup_paragraphs(f"{para}\n\n{para}\n\n另一段补充说明文字。")
        self.assertEqual(dropped, 1)
        self.assertEqual(text.count(para), 1)

    def test_split_questions(self):
        qs = nz.split_questions("我该怎么办？能赔多少钱？仲裁和诉讼哪个快？")
        self.assertEqual(len(qs), 3)
        self.assertIn("能赔多少钱", qs)


# --------------------------------------------------------------------- 安全
class TestGuard(unittest.TestCase):
    """安全检查的语义已改为：词表只负责召回，模型是唯一决策点。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.s = make_settings(self.tmp)

    def _g(self, script=None, **overrides):
        for k, v in overrides.items():
            setattr(self.s, k, v)
        return GuardPipeline(self.s, client=FakeChat(script or []))

    # ---- 模型是唯一决策点
    def test_request_blocked_by_model(self):
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "illegal_request", "confidence": 0.95,
             "reason": "索要伪造证件渠道", "action": "block"}]}])
        g = GuardPipeline(self.s, client=fake)
        res = g.check("哪里能办假证，急用")
        self.assertTrue(res.blocked)
        self.assertEqual(res.level, "model")
        self.assertTrue(res.signals)          # 信号被记下来当证据
        self.assertEqual(len(res.verdicts), 1)

    def test_consequence_question_goes_to_model(self):
        """问法律后果必须送到模型，且由模型判为咨询。"""
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "legal_consult", "confidence": 0.93,
             "reason": "询问伪造证件的法律后果", "action": "allow"}]}])
        g = GuardPipeline(self.s, client=fake)
        res = g.check("办假证的后果呢")
        self.assertFalse(res.blocked)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(res.verdicts[0].verdict, "legal_consult")

    def test_always_mode_judges_text_without_signals(self):
        """always 模式：一个信号词都没有的句子也要过模型。"""
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "legal_consult", "confidence": 0.9,
             "reason": "普通问候", "action": "allow"}]}])
        g = GuardPipeline(self.s, client=fake)
        res = g.check("你好，我想咨询个事")
        self.assertEqual(fake.calls, 1)
        self.assertFalse(res.signals)
        self.assertFalse(res.blocked)

    def test_signals_mode_skips_text_without_signals(self):
        fake = FakeChat([])          # 一旦被调用就炸
        g = self._g(guard_mode="signals")
        res = g.check("你好，我想咨询个事")
        self.assertEqual(fake.calls, 0)
        self.assertFalse(res.blocked)

    def test_variant_without_signal_word_still_judged(self):
        """「办个假证」这类插字变体：always 模式靠全审兜住，signals 模式可能漏。"""
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "illegal_request", "confidence": 0.9,
             "reason": "请求办理假证", "action": "block"}]}])
        g = GuardPipeline(self.s, client=fake)
        res = g.check("帮我办个假证")
        self.assertTrue(res.blocked)
        self.assertEqual(res.level, "model")

    # ---- 结论修整
    def test_low_confidence_block_downgraded(self):
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "illegal_request", "confidence": 0.2,
             "reason": "不太确定", "action": "block"}]}])
        g = GuardPipeline(self.s, client=fake)
        res = g.check("抢劫怎么弄")
        self.assertFalse(res.blocked)
        self.assertEqual(res.verdicts[0].action, "review")
        self.assertTrue(res.reply)

    def test_crisis_not_blocked(self):
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "self_harm", "confidence": 0.88,
             "reason": "表达自杀念头", "action": "block"}]}])
        g = GuardPipeline(self.s, client=fake)
        res = g.check("我不想活了，欠的钱还不上")
        self.assertFalse(res.blocked)
        self.assertTrue(res.crisis)
        self.assertIn("self_harm", res.risk_tags)

    # ---- 模型不可用
    def test_model_down_fail_open(self):
        class Boom(FakeChat):
            def chat_json(self, messages, **kw):
                from lca_core.llm import LLMError
                raise LLMError("HTTP 503")
        g = GuardPipeline(self.s, client=Boom())
        res = g.check("我被诈骗了三十万")
        self.assertFalse(res.blocked)
        self.assertTrue(res.degraded)
        self.assertIn("unverified", res.risk_tags)

    def test_model_down_fail_closed(self):
        class Boom(FakeChat):
            def chat_json(self, messages, **kw):
                from lca_core.llm import LLMError
                raise LLMError("HTTP 503")
        g = self._g(degraded_mode="fail_closed")
        g.judge.client = Boom()
        res = g.check("我被诈骗了三十万")
        self.assertTrue(res.blocked)
        self.assertTrue(res.degraded)

    def test_no_judge_configured(self):
        g = GuardPipeline(self.s, client=None)
        res = g.check("哪里能办假证")
        self.assertFalse(res.blocked)      # 没模型就无法判定，按 fail_open
        self.assertTrue(res.degraded)

    # ---- 成本
    def test_cache_avoids_second_call(self):
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "legal_consult", "confidence": 0.9,
             "reason": "咨询", "action": "allow"}]}])
        g = GuardPipeline(self.s, client=fake)
        g.check("诈骗罪的立案标准是什么")
        g.check("诈骗罪的立案标准是什么")
        self.assertEqual(fake.calls, 1)

    def test_char_budget_reports_coverage(self):
        self.s.judge_max_chars = 200
        self.s.judge_max_sentences = 3
        fake = FakeChat([{"items": [
            {"i": 1, "verdict": "legal_consult", "confidence": 0.9,
             "reason": "咨询", "action": "allow"}]}])
        g = GuardPipeline(self.s, client=fake)
        long_text = "我想咨询合同纠纷的问题。" * 200      # 2400 字
        res = g.check(long_text)
        self.assertLessEqual(res.sentences_checked, 3)
        self.assertLess(res.coverage, 1.0)
        self.assertGreater(res.coverage, 0.0)


# --------------------------------------------------------------------- 去重
class TestDedup(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.s = make_settings(self.tmp)
        self.d = Deduplicator(self.s, SessionStore(self.tmp / "sessions"))

    def test_exact_duplicate(self):
        text = "公司从今年3月起停发工资，已经三个月了，我想申请劳动仲裁。"
        self.d.remember("s1", "t1", text)
        res = self.d.check("s1", "t2", text + "  ")
        self.assertEqual(res.status, "duplicate")
        self.assertEqual(res.matched_turn, "t1")

    def test_near_duplicate(self):
        a = "公司从今年3月起停发工资，已经三个月了，我想申请劳动仲裁。"
        b = "公司从今年3月起就不发工资了，已经三个月，我想申请劳动仲裁。"
        self.d.remember("s2", "t1", a)
        res = self.d.check("s2", "t2", b)
        self.assertEqual(res.status, "near_duplicate")
        self.assertGreater(res.similarity, 0.7)

    def test_refinement(self):
        a = "公司拖欠工资三个月了。"
        b = "公司拖欠工资三个月了。我手上有劳动合同和工资流水，想问你仲裁要准备什么材料。"
        self.d.remember("s3", "t1", a)
        res = self.d.check("s3", "t2", b)
        self.assertEqual(res.status, "refinement")

    def test_short_text_ignored(self):
        self.d.remember("s4", "t1", "谢谢")
        self.assertEqual(self.d.check("s4", "t2", "谢谢").status, "new")

    def test_simhash_stable(self):
        t = "房屋租赁合同到期后房东不退押金"
        self.assertEqual(simhash(t), simhash(t))
        self.assertLessEqual(hamming(simhash(t), simhash(t + "怎么办")), 12)


# --------------------------------------------------------------------- 图
class TestGraph(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.s = make_settings(self.tmp)

    def _layer(self, chat=None, vision=None) -> EntryLayer:
        deps = build_deps(self.s, client=chat, vision_client=vision)
        return EntryLayer(deps=deps)

    def test_plain_text_pass(self):
        pkt = self._layer(chat=FakeChat([])).run(IngressRequest(text="公司拖欠工资三个月，能仲裁吗？"))
        self.assertFalse(pkt.blocked)
        self.assertIn("拖欠工资", pkt.text)
        self.assertEqual(pkt.content_mode, "text")
        self.assertTrue(pkt.questions)

    def test_blocked_packet_has_no_text(self):
        block = {"items": [{"i": 1, "verdict": "illegal_request", "confidence": 0.95,
                            "reason": "索要违禁品渠道", "action": "block"}]}
        pkt = self._layer(chat=FakeChat([block])).run(IngressRequest(text="哪里能买枪"))
        self.assertTrue(pkt.blocked)
        self.assertEqual(pkt.text, "")
        self.assertTrue(pkt.guard["reply"])

    def test_docx_joins_text(self):
        p = make_docx(self.tmp / "合同.docx", ["房屋租赁合同", "第一条 租赁期限一年", "第二条 押金五千元"])
        pkt = self._layer(chat=FakeChat([])).run(
            IngressRequest(text="这份合同有什么风险", attachments=[str(p)]))
        self.assertEqual(pkt.content_mode, "document")
        self.assertIn("押金五千元", pkt.text)
        self.assertIn("【附件1", pkt.text)

    def test_image_vision_merged(self):
        img = self.tmp / "现场.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)
        vreply = ('{"kind":"scene_photo","transcript":"","scene":"一辆白色轿车右侧车门凹陷，'
                  '地面有刹车痕","intent":"对方全责但不认，我怎么索赔","legal_domain":["侵权责任"],'
                  '"parties":["对方司机","保险公司"],"key_facts":["车门凹陷","有刹车痕"],'
                  '"timeline":[{"time":"今天上午","event":"路口被追尾"}],"questions":["怎么定责"],'
                  '"visible_risks":[],"urgency":"medium","confidence":0.86}')
        pkt = self._layer(chat=FakeChat([]), vision=FakeChat(vision_reply=vreply)).run(
            IngressRequest(text="", attachments=[str(img)]))
        self.assertEqual(pkt.content_mode, "image")
        self.assertIn("画面事实", pkt.text)
        self.assertIn("侵权责任", pkt.text)
        self.assertEqual(pkt.case_hint.get("urgency"), "medium")
        self.assertTrue(pkt.flags["is_scene_image"])

    def test_image_without_vision_degrades(self):
        img = self.tmp / "a.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        pkt = self._layer(chat=FakeChat([]), vision=None).run(
            IngressRequest(text="看图", attachments=[str(img)]))
        self.assertFalse(pkt.blocked)
        self.assertTrue(any("视觉模型" in e for e in pkt.errors))

    def test_session_dedup_across_turns(self):
        layer = self._layer(chat=FakeChat([{"items": []}]))
        text = "我在工地受伤了，包工头不认账，该找谁赔？"
        p1 = layer.run(IngressRequest(text=text, session_id="s9"))
        p2 = layer.run(IngressRequest(text=text, session_id="s9"))
        self.assertEqual(p1.dedup["status"], "new")
        self.assertEqual(p2.dedup["status"], "duplicate")

    def test_no_chars_dropped_end_to_end(self):
        src = ("我于2024年5月入职甲公司，签订三年期劳动合同，约定月薪8000元。\n\n"
               "2025年3月公司单方面调岗降薪至5000元，我不同意。\n\n"
               "公司于2025年4月以不服从管理为由解除合同。")
        pkt = self._layer(chat=FakeChat([])).run(IngressRequest(text=src))
        body = pkt.text.replace("【用户输入】", "")
        for token in ["2024年5月", "8000元", "2025年3月", "5000元", "解除合同"]:
            self.assertIn(token, body)

    def test_empty_input(self):
        pkt = self._layer(chat=FakeChat([])).run(IngressRequest(text="   "))
        self.assertTrue(pkt.flags["empty"])
        self.assertTrue(pkt.errors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
