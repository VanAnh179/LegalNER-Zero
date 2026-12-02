"""Unit tests for Tier 1 (Entity-Aware MBR + upgraded post-check) and Tier 2 (layout + chunking)."""

from __future__ import annotations

import unittest

from legalner_zero.mt_mbr_chunk import (
    compute_mbr_chrf,
    extract_translation_units,
    has_short_repetition_loop,
    is_hint_satisfied_v2,
    pack_chunks,
    parse_layout_v2,
    rebuild_document,
    select_entity_aware_mbr,
    sentence_chrf,
    split_overlong_unit,
    validate_retranslation_v2,
)


class Tier1MBRTest(unittest.TestCase):
    def test_chrf_identical_and_mbr_prefers_consensus(self) -> None:
        self.assertAlmostEqual(sentence_chrf("General Department of Taxation", "General Department of Taxation"), 100.0)
        self.assertEqual(sentence_chrf("", "nonempty"), 0.0)

        cands = [
            "PP. THE GENERAL DEPUTY GENERAL DEPUTY GENERAL",
            "Director General of the General Department of Taxation",
            "Director General of General Department of Taxation",
            "The Director General of the General Department of Taxation",
        ]
        scores = compute_mbr_chrf(cands)
        # Outlier repetition candidate must score lowest by MBR consensus.
        self.assertLess(scores[0], min(scores[1:]))

    def test_mid_phrase_plural_and_article_rescues_93_seg_000114(self) -> None:
        hint = {
            "label": "CO_QUAN",
            "vi": "Ngân hàng Chính sách xã hội tỉnh",
            "en": "provincial branch of the Vietnam Bank for Social Policies",
            "stripped_titles": [],
        }
        cand = (
            "- Coordinate with provincial branches of Vietnam Bank for Social Policies "
            "according to Decree No. 100/2015/ND-CP and Decree No. 49/2021/ND-CP."
        )
        self.assertTrue(is_hint_satisfied_v2(hint, cand))

    def test_short_repetition_loop_catches_73_seg_000028_without_fp(self) -> None:
        bad = (
            "PP. THE GENERAL DEPUTY GENERAL DEPUTY GENERAL Dang Ngoc Minh "
            "(Enclosed with Official Dispatch No. 08 dated October 5, 2023 of the General Department of Taxation)"
        )
        good = (
            "PP. DIRECTOR GENERAL DEPUTY DIRECTOR GENERAL Dang Ngoc Minh "
            "On reduction of land rent under Decision No. 25/2023/QD-TTg of the Prime Minister."
        )
        self.assertTrue(has_short_repetition_loop(bad))
        self.assertFalse(has_short_repetition_loop(good))

    def test_entity_aware_mbr_rejects_repetitive_greedy_and_picks_clean_sample(self) -> None:
        src = "KT. TỔNG CỤC TRƯỞNG (Kèm theo công điện số 08 ngày 05/10/2023 của Tổng cục Thuế)"
        base = "PP. CHIEF (Enclosed with Official Telegram No. 08 dated 05/10/2023 of Tax Department)"
        hint = {"label": "CO_QUAN", "vi": "Tổng cục Thuế", "en": "General Department of Taxation", "stripped_titles": []}
        cands = [
            {
                "mode": "greedy",
                "eos": True,
                "text": "PP. THE GENERAL DEPUTY GENERAL DEPUTY GENERAL (Enclosed with Official Telegram No. 08 dated October 5, 2023 of the General Department of Taxation)",
            },
            {
                "mode": "sample_1",
                "eos": True,
                "text": "PP. DIRECTOR GENERAL (Enclosed with Official Telegram No. 08 dated October 5, 2023 of the General Department of Taxation)",
            },
            {
                "mode": "sample_2",
                "eos": True,
                "text": "PP. DIRECTOR GENERAL (Enclosed with Official Telegram No. 08 dated October 5, 2023 of General Department of Taxation)",
            },
        ]
        res = select_entity_aware_mbr(
            source_vi=src,
            baseline_en=base,
            candidates=cands,
            accepted_hints=[hint],
            unsatisfied_hints=[hint],
        )
        self.assertEqual(res["decision"], "accepted_mbr")
        self.assertNotEqual(res["selected_mode"], "greedy")
        self.assertIn("General Department of Taxation", res["final_en"])
        self.assertFalse(has_short_repetition_loop(res["final_en"]))

    def test_validate_v2_accepts_93_seg_000114(self) -> None:
        src = "- Phối hợp cùng Ngân hàng Chính sách xã hội tỉnh theo Điều 16 Nghị định số 100/2015/NĐ-CP."
        base = "- Cooperate with Vietnam Bank for Social Policies under Article 16 Decree No. 100/2015/ND-CP."
        cand = "- Cooperate with provincial branches of Vietnam Bank for Social Policies under Article 16 of Decree No. 100/2015/ND-CP."
        hint = {
            "label": "CO_QUAN",
            "vi": "Ngân hàng Chính sách xã hội tỉnh",
            "en": "provincial branch of the Vietnam Bank for Social Policies",
            "stripped_titles": [],
        }
        val = validate_retranslation_v2(
            source_vi=src,
            baseline_en=base,
            candidate_en=cand,
            accepted_hints=[hint],
            unsatisfied_hints=[hint],
            eos=True,
        )
        self.assertTrue(val["accepted"], msg=str(val["failures"]))


class Tier2LayoutChunkTest(unittest.TestCase):
    def test_parse_layout_v2_separates_73_signature_appendix_and_table(self) -> None:
        sample = (
            "  Tổng cục Thuế đề nghị các đơn vị thực hiện.\n\n"
            "                                                              KT. TỔNG CỤC TRƯỞNG\n"
            "PHÓ TỔNG CỤC TRƯỞNG\n"
            "Đặng Ngọc Minh\n"
            "PHỦ VỀ GIẢM TIỀN THUÊ ĐẤT NĂM 2023\n"
            "(Kèm theo công điện số 08 ngày 05 tháng 10 năm 2023 của Tổng cục Thuế)\n"
            "Đơn vị tính: triệu đồng\n"
            "Chỉ tiêu           Tổng số Tổng số hồ sơ     Tổng số thuế được\n"
            "1      Tổ chức, đơn vị,\n"
            "2      Hộ gia đình, cá nhân\n"
            "....\n"
        )
        blocks = parse_layout_v2(sample)
        kinds_by_text = [(b.kind, b.text) for b in blocks if b.text.strip()]
        # Signature role lines & signer name must NOT be glued into appendix/table.
        self.assertTrue(any(k == "signature_row" and "KT. TỔNG CỤC TRƯỞNG" in t for k, t in kinds_by_text))
        self.assertTrue(any(k == "signature_row" and t == "Đặng Ngọc Minh" for k, t in kinds_by_text))
        self.assertTrue(any(k == "heading" and "Kèm theo công điện" in t for k, t in kinds_by_text))
        self.assertTrue(any(k == "table_row" and "Chỉ tiêu" in t for k, t in kinds_by_text))
        # Signer name should remain untranslatable so MT cannot corrupt it.
        name_blk = next(b for b in blocks if b.text == "Đặng Ngọc Minh")
        self.assertFalse(name_blk.translatable)

        # Round-trip rebuild with identity translation preserves layout cleanly.
        units = extract_translation_units(blocks)
        rebuilt = rebuild_document(blocks, units, {u.unit_id: u.text for u in units})
        self.assertIn("Đặng Ngọc Minh\n", rebuilt)
        self.assertIn("....\n", rebuilt)

    def test_pack_chunks_breaks_before_heading_and_respects_budget(self) -> None:
        doc = (
            "Điều 1. Phạm vi\n"
            + ("Nội dung đoạn dài mô tả chi tiết phạm vi điều chỉnh của văn bản pháp luật. " * 6)
            + "\n"
            + "Điều 2. Đối tượng\n"
            + "Nội dung điều hai ngắn gọn.\n"
        )
        blocks = parse_layout_v2(doc)
        units = extract_translation_units(blocks)
        chunks = pack_chunks(units, budget_tokens=200)
        self.assertGreaterEqual(len(chunks), 2)
        # Second chunk should start at the heading 'Điều 2. Đối tượng'.
        self.assertEqual(chunks[1][0].kind, "heading")
        self.assertIn("Điều 2", chunks[1][0].text)

    def test_pipe_table_roundtrip_and_overlong_split(self) -> None:
        md = "| STT | Cơ quan |\n| --- | --- |\n| 1 | Tổng cục Thuế |\n"
        blocks = parse_layout_v2(md)
        units = extract_translation_units(blocks)
        mapping = {u.unit_id: f"EN({u.text})" for u in units}
        rebuilt = rebuild_document(blocks, units, mapping)
        self.assertIn("| EN(STT) | EN(Cơ quan) |", rebuilt)
        self.assertIn("| --- | --- |", rebuilt)
        self.assertIn("| EN(1) | EN(Tổng cục Thuế) |", rebuilt)

        long_text = ". ".join(f"Sentence number {i} with legal terms" for i in range(40)) + "."
        pieces = split_overlong_unit(long_text, budget_tokens=80, token_len_fn=lambda s: len(s.split()))
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(p.split()) <= 80 for p in pieces))


if __name__ == "__main__":
    unittest.main()
