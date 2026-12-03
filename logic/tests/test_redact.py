# -*- coding: utf-8 -*-
"""PII 脱敏测试：该遮的遮干净，不该遮的一个字都别动。

这组测试的重心其实是后半句。脱敏做过头比不做更糟——把金额、日期、姓名一起
遮掉，落盘的历史就再也回答不了"第二笔转账多少、哪天离职"，等于花代价毁数据。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core.redact import (enabled, redact, redact_obj,             # noqa: E402
                             set_ner_hook)


class RedactTest(unittest.TestCase):
    def test_id_card_masks_middle(self):
        self.assertEqual(redact("身份证 110101199003078515"),
                         "身份证 110101********8515")

    def test_mobile_masks_middle_four(self):
        self.assertEqual(redact("手机 13812345678"), "手机 138****5678")

    def test_bank_card_masks_middle(self):
        out = redact("卡号 6222021234567890123")
        self.assertIn("622202", out)
        self.assertIn("0123", out)
        self.assertNotIn("1234567890", out)

    def test_email_keeps_domain(self):
        self.assertEqual(redact("zhangsan.li@example.com"), "z***@example.com")

    def test_plate(self):
        self.assertEqual(redact("京A12345"), "京A***")

    def test_case_number_masks_serial_but_keeps_court(self):
        out = redact("案号（2024）京0105民初1234号已立案")
        self.assertIn("（2024）京0105民初", out)
        self.assertNotIn("1234号", out)
        self.assertIn("****号", out)

    def test_address_keeps_district_but_masks_door(self):
        out = redact("他住在北京市朝阳区建国路88号院3号楼502室")
        self.assertIn("北京市朝阳区", out, "管辖判断要靠省市与区县")
        self.assertIn("建国路", out)
        self.assertNotIn("502室", out)
        self.assertIn("详细门牌已隐去", out)

    def test_case_and_address_are_idempotent(self):
        once = redact("（2024）京0105民初1234号，朝阳区建国路88号")
        self.assertEqual(redact(once), once)

    def test_optional_ner_hook(self):
        set_ner_hook(lambda t: t.replace("朝阳区那套两居室", "〔住址已隐去〕"))
        try:
            self.assertEqual(redact("他住在朝阳区那套两居室"), "他住在〔住址已隐去〕")
        finally:
            set_ner_hook(None)

    def test_ner_hook_exception_is_swallowed(self):
        def boom(text):
            raise RuntimeError("NER 模型没加载")
        set_ner_hook(boom)
        try:
            self.assertEqual(redact("手机 13812345678"), "手机 138****5678")
        finally:
            set_ner_hook(None)

    def test_amounts_dates_names_are_kept(self):
        """这三样是分析赖以成立的事实，脱敏不许碰。"""
        text = "张三欠我 8000 元，欠了 3 个月，2024-01-05 在朝阳区离职"
        self.assertEqual(redact(text), text)

    def test_idempotent(self):
        once = redact("13812345678 / 110101199003078515 / a@b.com")
        self.assertEqual(redact(once), once, "二次落盘不能继续变形")

    def test_nothing_to_mask_is_untouched(self):
        text = "工资应当以货币形式按月支付给劳动者本人。"
        self.assertIs(redact(text), text, "无命中时不该产生新对象")

    def test_short_numbers_untouched(self):
        for s in ("8000", "12345", "20240101", "1381234567"):
            self.assertEqual(redact(s), s, s)

    def test_can_be_disabled_by_env(self):
        old = os.environ.get("LCA_REDACT")
        os.environ["LCA_REDACT"] = "0"
        try:
            self.assertFalse(enabled())
            self.assertEqual(redact("13812345678"), "13812345678")
        finally:
            if old is None:
                os.environ.pop("LCA_REDACT", None)
            else:
                os.environ["LCA_REDACT"] = old

    def test_non_string_passthrough(self):
        for v in (None, 1, 3.5, [], {}, True):
            self.assertEqual(redact(v), v)

    def test_redact_obj_recurses_but_keeps_keys(self):
        out = redact_obj({"phone": "13812345678",
                          "hits": [{"text": "联系 13900001111"}],
                          "meta": {"amount": 8000}})
        self.assertEqual(out["phone"], "138****5678")
        self.assertIn("phone", out, "键名是字段名，不能遮")
        self.assertEqual(out["hits"][0]["text"], "联系 139****1111")
        self.assertEqual(out["meta"]["amount"], 8000)

    def test_redact_obj_handles_deep_nesting(self):
        deep = {"a": {"b": {"c": {"d": "13812345678"}}}}
        self.assertEqual(redact_obj(deep)["a"]["b"]["c"]["d"], "138****5678")


class RedactWiringTest(unittest.TestCase):
    """光有函数没用：两个落盘点必须真的调用了它。"""

    def test_trace_file_is_redacted(self):
        from lca_core.trace import turn

        root = Path(tempfile.mkdtemp())
        with turn(session_id="pii", turn_id="t1") as tr:
            tr.event("test.event", detail="来电 13812345678，卡号 6222021234567890123")
        path = tr.save(root)
        self.assertTrue(path)
        blob = Path(path).read_text(encoding="utf-8")
        self.assertNotIn("13812345678", blob)
        self.assertIn("138****5678", blob)
        self.assertNotIn("1234567890", blob)

    def test_memory_turn_is_redacted(self):
        from agent_context.memory import MemoryStore
        from agent_context.types import TurnRecord

        store = MemoryStore(tempfile.mkdtemp())
        rec = TurnRecord(session_id="s1", turn_id="t1", index=1, ts=0.0,
                         question="我手机 13812345678 被登记了",
                         answer="先固定证据，金额 8000 元照实主张")
        store.append_turn(rec)
        blob = (Path(store.root) / "s1" / "turns.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("13812345678", blob)
        self.assertIn("138****5678", blob)
        self.assertIn("8000", blob, "金额必须留着：它是这条记忆的要点")

    def test_memory_summary_is_redacted(self):
        from agent_context.memory import MemoryStore

        store = MemoryStore(tempfile.mkdtemp())
        store.save_summary("s1", "当事人电话 13900001111，欠薪 3 个月", 3, turns=3)
        path = Path(store.root) / "s1" / "summary.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("13900001111", data["text"])
        self.assertIn("欠薪 3 个月", data["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
