import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from legalner_zero.hymt2_demo import (
    GlossaryEntry,
    build_glossary_index,
    build_hy_terms_prompt,
    filter_entities_for_hints,
    is_hint_satisfied,
    plan_demo_segments,
    select_hints_for_retranslation,
    strip_leading_title,
    validate_retranslation,
)

RUNNER_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_hymt2_demo.py"
spec = importlib.util.spec_from_file_location("run_hymt2_demo", RUNNER_SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


GLOSSARY = build_glossary_index(
    [
        GlossaryEntry("Tổng cục Thuế", "General Department of Taxation", ("TỔNG CỤC THUẾ",)),
        GlossaryEntry("Bộ Tài nguyên và Môi trường", "Ministry of Natural Resources and Environment"),
        GlossaryEntry("Tổng cục Quản lý đất đai", "General Department of Land Administration"),
        GlossaryEntry("Tổng cục Thống kê", "General Statistics Office"),
        GlossaryEntry("Bộ Kế hoạch và Đầu tư", "Ministry of Planning and Investment"),
        GlossaryEntry("Chính phủ", "Government", ("CHÍNH PHỦ",)),
        GlossaryEntry("Ủy ban nhân dân cấp tỉnh", "provincial People's Committee"),
        GlossaryEntry("Tòa án nhân dân tối cao", "Supreme People's Court", ("Toà án nhân dân tối cao",)),
        GlossaryEntry("Bộ Ngoại giao", "Ministry of Foreign Affairs"),
        GlossaryEntry("Cục Quản lý nhà và thị trường bất động sản", "Housing and Real Estate Market Management Agency"),
    ]
)


class Hymt2DemoFilterTest(unittest.TestCase):
    def test_title_stripping_and_glossary_match(self):
        cleaned, titles = strip_leading_title("Tổng cục trưởng Tổng cục Quản lý đất đai")
        self.assertEqual(cleaned, "Tổng cục Quản lý đất đai")
        self.assertEqual(titles, ["Tổng cục trưởng"])

        text = "Theo đề nghị của Tổng cục trưởng Tổng cục Quản lý đất đai và Bộ trưởng Bộ Tài nguyên và Môi trường."
        spans = [
            {"label": "CO_QUAN", "text": "Tổng cục trưởng Tổng cục Quản lý đất đai", "start": 17, "end": 57},
            {"label": "CO_QUAN", "text": "Bộ trưởng Bộ Tài nguyên và Môi trường", "start": 61, "end": 98},
        ]
        hints, decisions = filter_entities_for_hints(
            domain="Bat_dong_san",
            source_text=text,
            pred_b_entities=spans,
            glossary_index=GLOSSARY,
        )
        self.assertEqual([h["vi"] for h in hints], ["Tổng cục Quản lý đất đai", "Bộ Tài nguyên và Môi trường"])
        self.assertTrue(all(d["status"] == "accepted" for d in decisions))

    def test_compound_co_quan_split_requires_all_parts_in_glossary(self):
        text = "- Đơn vị phối hợp: Tổng cục Thống kê - Bộ Kế hoạch và Đầu tư;"
        hints, decisions = filter_entities_for_hints(
            domain="Bat_dong_san",
            source_text=text,
            pred_b_entities=[
                {"label": "CO_QUAN", "text": "Tổng cục Thống kê - Bộ Kế hoạch và Đầu tư", "start": 19, "end": 60}
            ],
            glossary_index=GLOSSARY,
        )
        self.assertEqual([h["vi"] for h in hints], ["Tổng cục Thống kê", "Bộ Kế hoạch và Đầu tư"])
        self.assertEqual(decisions[0]["reason"], "compound_split_all_matched")

        # Partial unknown compound must be rejected completely
        bad_hints, bad_dec = filter_entities_for_hints(
            domain="Bat_dong_san",
            source_text="Tổng cục Thống kê - cơ quan không rõ",
            pred_b_entities=[
                {"label": "CO_QUAN", "text": "Tổng cục Thống kê - cơ quan không rõ", "start": 0, "end": 36}
            ],
            glossary_index=GLOSSARY,
        )
        self.assertEqual(bad_hints, [])
        self.assertEqual(bad_dec[0]["status"], "rejected")

    def test_prime_minister_guard_and_fp_rejection(self):
        text = "Theo Quyết định của Thủ tướng Chính phủ, cơ quan thuế quản lý thực hiện."
        start_cp = text.index("Chính phủ")
        start_fp = text.index("cơ quan thuế quản lý")
        hints, decisions = filter_entities_for_hints(
            domain="Bat_dong_san",
            source_text=text,
            pred_b_entities=[
                {"label": "CO_QUAN", "text": "Chính phủ", "start": start_cp, "end": start_cp + 9},
                {"label": "CO_QUAN", "text": "cơ quan thuế quản lý", "start": start_fp, "end": start_fp + 20},
            ],
            glossary_index=GLOSSARY,
        )
        self.assertEqual(hints, [])
        self.assertEqual(decisions[0]["reason"], "prime_minister_guard")
        self.assertEqual(decisions[1]["reason"], "not_in_glossary")

    def test_tone_normalization_for_toa_an(self):
        text = "Theo quy định do Toà án nhân dân tối cao phối hợp với Bộ Ngoại giao."
        hints, _ = filter_entities_for_hints(
            domain="Thu_tuc_to_tung",
            source_text=text,
            pred_b_entities=[
                {"label": "CO_QUAN", "text": "Toà án nhân dân tối cao", "start": 17, "end": 40},
            ],
            glossary_index=GLOSSARY,
        )
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints[0]["vi"], "Tòa án nhân dân tối cao")
        self.assertEqual(hints[0]["en"], "Supreme People's Court")

    def test_van_ban_enabled_on_bds_and_disabled_on_tttt(self):
        bds_text = (
            "Theo Điều 4 Quyết định số 25/2023/QĐ-TTg của Thủ tướng Chính phủ và "
            "Nghị định số 81/2017/NĐ-CP ngày 17/7/2017, ban hành Quyết định giảm tiền thuê đất."
        )
        bds_hints, bds_dec = filter_entities_for_hints(
            domain="Bat_dong_san",
            source_text=bds_text,
            pred_b_entities=[
                {"label": "VAN_BAN", "text": "Điều 4 Quyết định số 25/2023/QĐ-TTg của Thủ tướng Chính phủ", "start": 5, "end": 64},
                {"label": "VAN_BAN", "text": "Nghị định số 81/2017/NĐ-CP ngày 17/7/2017", "start": 68, "end": 109},
                {"label": "VAN_BAN", "text": "Quyết định giảm tiền thuê đất", "start": 120, "end": 149},
            ],
            glossary_index=GLOSSARY,
        )
        self.assertEqual([(h["vi"], h["en"]) for h in bds_hints], [
            ("25/2023/QĐ-TTg", "25/2023/QD-TTg"),
            ("81/2017/NĐ-CP", "81/2017/ND-CP"),
        ])
        self.assertEqual(bds_dec[2]["status"], "rejected")
        self.assertEqual(bds_dec[2]["reason"], "no_doc_code")

        tttt_hints, tttt_dec = filter_entities_for_hints(
            domain="Thu_tuc_to_tung",
            source_text="Căn cứ Luật Chứng khoán và Nghị định 10/2020/NĐ-CP;",
            pred_b_entities=[
                {"label": "VAN_BAN", "text": "Luật Chứng khoán", "start": 7, "end": 23},
                {"label": "VAN_BAN", "text": "Nghị định 10/2020/NĐ-CP", "start": 27, "end": 50},
            ],
            glossary_index=GLOSSARY,
        )
        self.assertEqual(tttt_hints, [])
        self.assertTrue(all(d["reason"] == "van_ban_disabled_for_domain" for d in tttt_dec))

    def test_minister_and_plural_satisfaction(self):
        minister_hint = {
            "label": "CO_QUAN",
            "vi": "Bộ Tài nguyên và Môi trường",
            "en": "Ministry of Natural Resources and Environment",
            "stripped_titles": ["Bộ trưởng"],
        }
        self.assertTrue(
            is_hint_satisfied(
                minister_hint,
                "Circular of the Minister of Natural Resources and Environment on land use.",
            )
        )
        pc_hint = {
            "label": "CO_QUAN",
            "vi": "Ủy ban nhân dân cấp tỉnh",
            "en": "provincial People's Committee",
            "stripped_titles": [],
        }
        self.assertTrue(
            is_hint_satisfied(
                pc_hint,
                "cooperate with provincial People\u2019s Committees in inspection.",
            )
        )

    def test_hy_terms_prompt_format(self):
        user_p, chat_p = build_hy_terms_prompt(
            "Tổng cục Thuế hướng dẫn thực hiện.",
            [{"vi": "Tổng cục Thuế", "en": "General Department of Taxation"}],
        )
        self.assertTrue(user_p.startswith("Reference the following translations:\nTổng cục Thuế translates to General Department of Taxation"))
        self.assertIn("Note that you must ONLY output the translated result", user_p)
        self.assertTrue(chat_p.startswith("<｜hy_begin▁of▁sentence｜><｜hy_User｜>"))
        self.assertTrue(chat_p.endswith("<｜hy_Assistant｜>"))


class Hymt2DemoValidationTest(unittest.TestCase):
    def test_accepts_valid_fix_with_date_month_and_code(self):
        src = "- Ngày 03/10/2023, Tổng cục Thuế triển khai Quyết định số 25/2023/QĐ-TTg."
        base = "- On October 03, 2023, the Tax Agency implemented Decision No. 25/2023/QD-TTg."
        cand = "- On October 3, 2023, the General Department of Taxation implemented Decision No. 25/2023/QD-TTg."
        hints = [
            {"label": "CO_QUAN", "vi": "Tổng cục Thuế", "en": "General Department of Taxation", "stripped_titles": []},
            {"label": "VAN_BAN", "vi": "25/2023/QĐ-TTg", "en": "25/2023/QD-TTg", "stripped_titles": []},
        ]
        should, unsat, _ = select_hints_for_retranslation(hints, base)
        self.assertTrue(should)
        self.assertEqual([h["vi"] for h in unsat], ["Tổng cục Thuế"])
        val = validate_retranslation(
            source_vi=src,
            baseline_en=base,
            candidate_en=cand,
            accepted_hints=hints,
            unsatisfied_hints=unsat,
            eos=True,
        )
        self.assertTrue(val["accepted"], val)

    def test_rejects_broken_numbers_codes_markers_or_unfixed_entity(self):
        src = "- Ngày 03/10/2023, Tổng cục Thuế triển khai Quyết định số 25/2023/QĐ-TTg."
        base = "- On October 03, 2023, the Tax Agency implemented Decision No. 25/2023/QD-TTg."
        hints = [
            {"label": "CO_QUAN", "vi": "Tổng cục Thuế", "en": "General Department of Taxation", "stripped_titles": []},
            {"label": "VAN_BAN", "vi": "25/2023/QĐ-TTg", "en": "25/2023/QD-TTg", "stripped_titles": []},
        ]
        unsat = [hints[0]]

        # Missing doc code
        v_code = validate_retranslation(
            source_vi=src,
            baseline_en=base,
            candidate_en="- On October 3, 2023, the General Department of Taxation implemented Decision No. 25/2023.",
            accepted_hints=hints,
            unsatisfied_hints=unsat,
        )
        self.assertFalse(v_code["accepted"])
        self.assertTrue(any("missing_doc_codes" in f for f in v_code["failures"]))

        # Missing year number
        v_num = validate_retranslation(
            source_vi=src,
            baseline_en=base,
            candidate_en="- On October 3, the General Department of Taxation implemented Decision No. 25/2023/QD-TTg.",
            accepted_hints=hints,
            unsatisfied_hints=unsat,
        )
        self.assertFalse(v_num["accepted"])
        self.assertTrue(any("missing_numbers" in f for f in v_num["failures"]))

        # Lost leading bullet
        v_bullet = validate_retranslation(
            source_vi=src,
            baseline_en=base,
            candidate_en="On October 3, 2023, the General Department of Taxation implemented Decision No. 25/2023/QD-TTg.",
            accepted_hints=hints,
            unsatisfied_hints=unsat,
        )
        self.assertFalse(v_bullet["accepted"])
        self.assertIn("leading_marker_lost", v_bullet["failures"])

        # Target entity not fixed
        v_unfixed = validate_retranslation(
            source_vi=src,
            baseline_en=base,
            candidate_en="- On October 3, 2023, the Tax Agency implemented Decision No. 25/2023/QD-TTg.",
            accepted_hints=hints,
            unsatisfied_hints=unsat,
        )
        self.assertFalse(v_unfixed["accepted"])
        self.assertIn("target_entity_not_fixed", v_unfixed["failures"])

        # Truncated output (eos=False)
        v_eos = validate_retranslation(
            source_vi=src,
            baseline_en=base,
            candidate_en="- On October 3, 2023, the General Department of Taxation implemented Decision No. 25/2023/QD-TTg.",
            accepted_hints=hints,
            unsatisfied_hints=unsat,
            eos=False,
        )
        self.assertFalse(v_eos["accepted"])
        self.assertIn("truncated_no_eos", v_eos["failures"])

    def test_end_to_end_pipeline_single_attempt_and_fallback(self):
        baseline_by_id = {
            "Bat_dong_san/1:SEG_1": {
                "segment_id": "Bat_dong_san/1:SEG_1",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "text": "Tổng cục Thuế hướng dẫn năm 2023.",
                "hy_mt2_en": "Tax Agency guides in 2023.",
                "pred_b_entities": [{"label": "CO_QUAN", "text": "Tổng cục Thuế", "start": 0, "end": 13}],
            },
            "Bat_dong_san/1:SEG_2": {
                "segment_id": "Bat_dong_san/1:SEG_2",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "text": "Tổng cục Thuế hướng dẫn năm 2024.",
                "hy_mt2_en": "Tax Agency guides in 2024.",
                "pred_b_entities": [{"label": "CO_QUAN", "text": "Tổng cục Thuế", "start": 0, "end": 13}],
            },
            "Bat_dong_san/1:SEG_3": {
                "segment_id": "Bat_dong_san/1:SEG_3",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "text": "Bộ Ngoại giao thực hiện.",
                "hy_mt2_en": "The Ministry of Foreign Affairs implements.",
                "pred_b_entities": [{"label": "CO_QUAN", "text": "Bộ Ngoại giao", "start": 0, "end": 13}],
            },
        }
        plans = plan_demo_segments(
            demo_ids=list(baseline_by_id),
            baseline_by_id=baseline_by_id,
            glossary_index=GLOSSARY,
        )
        calls = []

        def fake_translate(src: str, _prompt: str) -> dict:
            calls.append(src)
            if "2023" in src:
                return {"text": "The General Department of Taxation guides in 2023.", "eos": True, "seconds": 0.5}
            # Drops year 2024 -> must be rejected and fall back to baseline
            return {"text": "The General Department of Taxation guides.", "eos": True, "seconds": 0.4}

        logs, pairs, summary = runner.execute_demo_pipeline(plans=plans, translate_fn=fake_translate, dry_run=False)
        self.assertEqual(len(calls), 2)
        self.assertEqual([p["decision"] for p in pairs], [
            "accepted_retranslation",
            "rejected_fallback",
            "skipped_baseline_ok",
        ])
        self.assertEqual(pairs[0]["final_en"], "The General Department of Taxation guides in 2023.")
        self.assertEqual(pairs[1]["final_en"], "Tax Agency guides in 2024.")
        self.assertTrue(all(p["attempts"] <= 1 for p in pairs))
        self.assertEqual(summary["total_retranslation_attempts"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            paths = runner.write_demo_outputs(Path(tmp), logs, pairs, summary)
            self.assertTrue(all(p.exists() for p in paths))


if __name__ == "__main__":
    unittest.main()
