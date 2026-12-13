import unittest

from legalner_zero.v2.guideline_schema import (
    build_gollie_zero_shot_messages,
    build_teacher_zero_shot_messages,
    parse_json_entity_response,
    verify_zero_shot_purity,
)
from legalner_zero.v2.guideline_verifier import (
    aggregate_triview_consensus,
    verify_and_calibrate_span,
    verify_bilingual_match,
)


class GuidelineAndConsensusTest(unittest.TestCase):
    def test_zero_shot_prompts_contain_zero_demonstrations(self):
        t_msgs = build_teacher_zero_shot_messages("Theo Nghị định số 100/2015/NĐ-CP.", "Điều 1. Phạm vi")
        g_msgs = build_gollie_zero_shot_messages("Theo Nghị định số 100/2015/NĐ-CP.", "Điều 1. Phạm vi")
        verify_zero_shot_purity(t_msgs)
        verify_zero_shot_purity(g_msgs)

        with self.assertRaisesRegex(ValueError, "Zero-shot purity violation"):
            verify_zero_shot_purity([{"role": "system", "content": "Ví dụ: Bộ Tư pháp -> CO_QUAN"}])

    def test_parse_json_entity_response_handles_repeated_spans(self):
        text = "Bộ Tư pháp phối hợp với Bộ Tư pháp tỉnh."
        raw = '```json\n{"entities": [{"text": "Bộ Tư pháp", "label": "CO_QUAN"}, {"text": "Bộ Tư pháp", "label": "CO_QUAN"}]}\n```'
        parsed = parse_json_entity_response(raw, text)
        self.assertEqual([(p["start"], p["end"]) for p in parsed], [(0, 10), (24, 34)])

    def test_view3_calibrates_boundaries_and_synthesizes_hard_negatives(self):
        text1 = "Theo đề nghị của Bộ trưởng Bộ Tài nguyên và Môi trường."
        s1 = text1.index("Bộ trưởng")
        e1 = text1.index(".")
        v1 = verify_and_calibrate_span(text1, s1, e1, "CO_QUAN")
        self.assertEqual(v1["status"], "trimmed")
        self.assertEqual(v1["span"]["text"], "Bộ Tài nguyên và Môi trường")
        self.assertEqual(v1["hard_negative"]["negative_type"], "boundary_overshoot")

        text2 = "Căn cứ Thông tư số 28/2014/TT-BTNMT ngày 02 tháng 6 năm 2014 của Bộ Tài nguyên."
        s2 = text2.index("Thông tư")
        e2 = text2.index(" của")
        v2 = verify_and_calibrate_span(text2, s2, e2, "VAN_BAN")
        self.assertEqual(v2["status"], "trimmed")
        self.assertEqual(v2["span"]["text"], "Thông tư số 28/2014/TT-BTNMT")

        # Without doc code, issuance date must be preserved.
        text3 = "Áp dụng Luật Đất đai ngày 29 tháng 11 năm 2013."
        v3 = verify_and_calibrate_span(text3, 8, len(text3) - 1, "VAN_BAN")
        self.assertEqual(v3["status"], "kept")
        self.assertEqual(v3["span"]["text"], "Luật Đất đai ngày 29 tháng 11 năm 2013")

        # Exclusions become hard negatives.
        text4 = "Theo ủy thác của Tòa án nước ngoài và công điện số 08 ngày 05/10/2023."
        v4_a = verify_and_calibrate_span(text4, text4.index("Tòa án nước ngoài"), text4.index(" và"), "CO_QUAN")
        self.assertEqual(v4_a["status"], "rejected")
        self.assertEqual(v4_a["hard_negative"]["negative_type"], "generic_agency_exclusion")

        v4_b = verify_and_calibrate_span(text4, text4.index("công điện"), len(text4) - 1, "VAN_BAN")
        self.assertEqual(v4_b["status"], "rejected")
        self.assertEqual(v4_b["hard_negative"]["negative_type"], "non_normative_doc")

    def test_triview_consensus_and_glossary_extraction(self):
        vi = "Theo đề nghị của Bộ trưởng Bộ Tư pháp và Thông tư số 12/2020/TT-BTP."
        en = "At the proposal of the Minister of Justice and Circular No. 12/2020/TT-BTP."
        run1 = [
            {"start": vi.index("Bộ trưởng"), "end": vi.index(" và"), "label": "CO_QUAN", "en_gloss": "Ministry of Justice"},
            {"start": vi.index("Thông tư"), "end": len(vi) - 1, "label": "VAN_BAN", "en_gloss": "Circular 12/2020/TT-BTP"},
        ]
        run2 = [
            {"start": vi.index("Bộ Tư pháp"), "end": vi.index(" và"), "label": "CO_QUAN", "en_gloss": "Ministry of Justice"},
            {"start": vi.index("Thông tư"), "end": len(vi) - 1, "label": "VAN_BAN", "en_gloss": "Circular 12/2020/TT-BTP"},
        ]
        run3 = [
            {"start": vi.index("Bộ Tư pháp"), "end": vi.index(" và"), "label": "CO_QUAN", "en_gloss": "Ministry of Justice"},
        ]
        res = aggregate_triview_consensus(vi, en, [run1, run2, run3], min_votes=2)
        self.assertEqual(len(res["entities"]), 2)
        self.assertTrue(any(e["text"] == "Bộ Tư pháp" and e["consensus_tier"] == "high" for e in res["entities"]))
        self.assertTrue(any(g["vi"] == "Bộ Tư pháp" and g["en"] == "Ministry of Justice" for g in res["glossary_pairs"]))
        self.assertTrue(any(n["negative_type"] == "boundary_overshoot" for n in res["hard_negatives"]))

        # Verify code normalization (Đ -> D) for VAN_BAN bilingual matching.
        m = verify_bilingual_match("Nghị định số 100/2015/NĐ-CP", "VAN_BAN", "", "Pursuant to Decree 100/2015/ND-CP.")
        self.assertTrue(m["matched"])

    def test_bilingual_match_handles_agency_morphology_and_rejects_mismatch(self):
        matched = verify_bilingual_match(
            "Bộ Tư pháp",
            "CO_QUAN",
            "Ministry of Justice",
            "At the proposal of the Minister of Justice.",
        )
        self.assertTrue(matched["matched"])
        self.assertEqual(matched["bilingual_score"], 1.0)

        mismatched = verify_bilingual_match(
            "Bộ Tư pháp",
            "CO_QUAN",
            "Ministry of Justice",
            "Pursuant to the Ministry of Finance regulations.",
        )
        self.assertFalse(mismatched["matched"])


if __name__ == "__main__":
    unittest.main()
