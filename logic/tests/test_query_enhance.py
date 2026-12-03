# -*- coding: utf-8 -*-
"""查询增强回归：伤情主题补实体、地域收敛、家暴例外、不重复追加。"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("LCA_OFFLINE", "1")

from retrieval.engine import _merge_raw                  # noqa: E402
from retrieval.exact import cn2int, parse_strong_article, slice_article  # noqa: E402
from retrieval.query_enhance import (detect_region, detect_time_scope,  # noqa: E402
                                     enhance)


class RegionMergeTest(unittest.TestCase):
    def test_national_and_local_merged_by_score(self):
        a = [{"chunk_id": "c1", "title": "治安管理处罚法", "_score": 0.8},
             {"chunk_id": "c2", "title": "民法典", "_score": 0.6}]
        b = [{"chunk_id": "c3", "title": "保定条例", "_score": 0.9},
             {"chunk_id": "c1", "title": "治安管理处罚法", "_score": 0.8}]
        out = _merge_raw(a, b, 10)
        self.assertEqual([h["chunk_id"] for h in out], ["c3", "c1", "c2"])

    def test_top_limits_after_merge(self):
        a = [{"chunk_id": str(i), "_score": i / 10} for i in range(3)]
        b = [{"chunk_id": str(i + 3), "_score": i / 10} for i in range(3)]
        self.assertEqual(len(_merge_raw(a, b, 4)), 4)


class QueryEnhanceTest(unittest.TestCase):
    def test_injury_query_gets_legal_entities(self):
        p = enhance("被打伤 鼻子流血 伤情鉴定")
        self.assertEqual(p.theme, "伤情/斗殴")
        self.assertIn("治安管理处罚法", p.expanded)
        self.assertIn("民法典侵权责任编", p.expanded)
        self.assertEqual(p.region, "全国")
        self.assertIn("中华人民共和国治安管理处罚法", p.laws)

    def test_no_region_when_user_names_city(self):
        p = enhance("保定 被打伤 怎么赔偿")
        self.assertEqual(p.region, "保定")
        self.assertNotEqual(p.region, "全国")
        self.assertIn("保定", p.expanded)

    def test_domestic_violence_also_defaults_to_national(self):
        """全局规则：即便说家暴，没点名地区也不召回地方法规。

        全国库里有《反家庭暴力法》，核心依据不会丢；地方条例只在用户
        明确说地区时才放行，这是资源优化的统一口径。
        """
        p = enhance("老公家暴打伤我 鼻子流血 怎么办")
        self.assertEqual(p.theme, "伤情/斗殴")
        self.assertEqual(p.region, "全国")
        self.assertTrue(any("默认只检索全国性法律" in n for n in p.notes))

    def test_existing_entities_not_duplicated(self):
        q = "殴打他人 治安管理处罚法 人身损害赔偿"
        p = enhance(q)
        self.assertEqual(p.expanded.count("治安管理处罚法"), 1)

    def test_unrelated_query_still_national(self):
        """全局默认：任何主题、哪怕没命中主题规则，都只检索全国性法律。"""
        p = enhance("合同违约金怎么算")
        self.assertEqual(p.theme, "")
        self.assertEqual(p.expanded, "合同违约金怎么算")
        self.assertEqual(p.region, "全国")

    def test_every_unlocated_query_is_national(self):
        """逐条验证：不同主题只要没地名，一律全国，没有主题例外。"""
        for q in ("专利侵权怎么维权", "离婚财产怎么分", "公司股东纠纷",
                  "交通事故赔偿", "拖欠工资", "你好", "iterator"):
            with self.subTest(q=q):
                self.assertEqual(enhance(q).region, "全国", q)

    def test_region_hint_survives_planner_rewriting(self):
        """Planner 把"保定"从检索词里丢了，也要从用户原话里找回。"""
        p = enhance("故意伤害 伤情鉴定 治安管理处罚法",
                    region_hint="我在保定被别人打伤了，鼻子流血")
        self.assertEqual(p.region, "保定")
        self.assertTrue(any("保定" in n for n in p.notes))

    def test_region_detection(self):
        self.assertEqual(detect_region("贵州的案子"), "贵州")
        self.assertEqual(detect_region("深圳公司拖欠工资"), "深圳")
        self.assertEqual(detect_region("这里的规定是什么"), "")

    def test_empty_query_safe(self):
        p = enhance("")
        self.assertEqual(p.expanded, "")
        self.assertEqual(p.theme, "")
        self.assertEqual(p.region, "全国")

    def test_to_dict(self):
        d = enhance("被别人打伤").to_dict()
        self.assertIn("theme", d)
        self.assertIn("expanded", d)
        self.assertIn("region", d)


class TimeRouteTest(unittest.TestCase):
    def test_historical_year_opens_superseded_laws(self):
        p = enhance("2015年的时候，我把别人借给我的车抵押了，当时法律怎么规定")
        self.assertEqual(p.time_scope, "historical")
        self.assertEqual(p.year, 2015)
        self.assertTrue(p.allow_superseded)
        self.assertIn("物权法", p.expanded)
        self.assertIn("法不溯及既往", p.expanded)

    def test_current_question_keeps_valid_only(self):
        p = enhance("《民法典》第五百七十七条具体怎么规定")
        self.assertEqual(p.time_scope, "current")
        self.assertFalse(p.allow_superseded)

    def test_marker_without_year(self):
        scope, year, note = detect_time_scope("当时法律是怎么规定的")
        self.assertEqual(scope, "historical")
        self.assertEqual(year, 0)
        self.assertIn("历史", note)


class StrongArticleTest(unittest.TestCase):
    def test_chinese_article_number(self):
        self.assertEqual(cn2int("五百七十七"), 577)
        self.assertEqual(cn2int("一千一百九十一"), 1191)
        self.assertEqual(cn2int("577"), 577)

    def test_parse_law_and_article(self):
        s = parse_strong_article("《民法典》第五百七十七条具体是怎么规定的？")
        self.assertIsNotNone(s)
        self.assertEqual(s.law, "中华人民共和国民法典")
        self.assertEqual(s.number, 577)
        self.assertEqual(s.label, "第五百七十七条")

    def test_bare_article_is_not_strong_enough(self):
        self.assertIsNone(parse_strong_article("第五百七十七条怎么理解"))

    def test_bare_law_name_and_article(self):
        s = parse_strong_article("宪法第一条")
        self.assertIsNotNone(s)
        self.assertEqual(s.law, "中华人民共和国宪法")
        self.assertEqual(s.number, 1)
        self.assertEqual(s.label, "第一条")

    def test_arabic_article_without_prefix(self):
        s = parse_strong_article("民法典577条")
        self.assertIsNotNone(s)
        self.assertEqual(s.number, 577)
        self.assertEqual(s.label, "第577条")

    def test_generic_law_name(self):
        s = parse_strong_article("行政处罚法第三十三条")
        self.assertIsNotNone(s)
        self.assertEqual(s.law, "中华人民共和国行政处罚法")
        self.assertEqual(s.number, 33)

    def test_slice_only_target_article(self):
        text = ("第五百七十六条 前条内容。\n"
                "第五百七十七条 目标条文。\n"
                "第五百七十八条 后条内容。")
        out = slice_article(text, "第五百七十七条")
        self.assertIn("目标条文", out)
        self.assertNotIn("前条内容", out)
        self.assertNotIn("后条内容", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
