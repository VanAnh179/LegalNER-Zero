import unittest

from legalner_zero.v2.data_prep import (
    bio_tokens_to_char_spans,
    is_near_duplicate,
    map_intlawner_records,
    map_pap_ner_records,
    prepare_silver_candidates,
)


class DataPrepV2Test(unittest.TestCase):
    def test_near_duplicate_and_leakage_blocking(self):
        forbidden = ["ủy ban nhân dân tỉnh đồng nai ban hành quyết định này."]
        self.assertTrue(is_near_duplicate("Ủy ban nhân dân tỉnh Đồng Nai ban hành quyết định này!", forbidden, 0.85))
        self.assertFalse(is_near_duplicate("Hoàn toàn là một điều khoản khác biệt về sở hữu trí tuệ.", forbidden, 0.85))

        train_rows = [
            {"segment_id": "d1:SEG_0", "sample_id": "d1", "domain": "Lao_dong", "kind": "body", "start": 0,
             "text": "Bộ Lao động ban hành Thông tư số 01/2020/TT-BLĐTBXH hướng dẫn thực hiện.", "en_text": "Ministry of Labor..."},
            {"segment_id": "d2:SEG_0", "sample_id": "d2", "domain": "Bat_dong_san", "kind": "body", "start": 0,
             "text": "Chính phủ quy định chi tiết Luật Đất đai.", "en_text": "Government regulates..."},
            {"segment_id": "d3:SEG_0", "sample_id": "d3", "domain": "Thuong_mai", "kind": "body", "start": 0,
             "text": "Ủy ban nhân dân tỉnh Đồng Nai ban hành quyết định này.", "en_text": "Dong Nai PPC..."},
            {"segment_id": "d4:SEG_0", "sample_id": "d4", "domain": "Thuong_mai", "kind": "body", "start": 0,
             "text": "Bộ Công Thương chủ trì phối hợp với Bộ Tài chính thực hiện kiểm tra.", "en_text": "MOIT coordinates..."},
        ]
        s_train, s_dev, stats = prepare_silver_candidates(
            train_rows,
            forbidden,
            forbidden_sample_ids={"dev_doc"},
            target_train=1,
            target_dev=1,
        )
        all_ids = {r["segment_id"] for r in s_train + s_dev}
        self.assertNotIn("d2:SEG_0", all_ids)
        self.assertNotIn("d3:SEG_0", all_ids)
        self.assertEqual(stats["skipped_forbidden_scope"], 1)
        self.assertEqual(stats["skipped_near_duplicate"], 1)
        # Document-level split ensures zero sample_id overlap between silver_train and silver_dev.
        self.assertFalse({r["sample_id"] for r in s_train} & {r["sample_id"] for r in s_dev})

    def test_bio_tokens_and_pap_ner_mapping(self):
        tokens = ["Bộ", "Tư", "pháp", "ban", "hành", "Thông", "tư", "01/2024", "ngày", "10/10"]
        tags = ["B-CQ", "I-CQ", "I-CQ", "O", "O", "B-VBPL", "I-VBPL", "I-VBPL", "B-NG", "I-NG"]
        text, spans = bio_tokens_to_char_spans(tokens, tags, {"CQ": "CO_QUAN", "VBPL": "VAN_BAN"})
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0]["text"], "Bộ Tư pháp")
        self.assertEqual(spans[0]["label"], "CO_QUAN")
        self.assertEqual(spans[1]["text"], "Thông tư 01/2024")
        self.assertEqual(spans[1]["label"], "VAN_BAN")
        for s in spans:
            self.assertEqual(text[s["start"] : s["end"]], s["text"])

        mapped = map_pap_ner_records(
            [
                {"procedure_id": "P1", "tokens": tokens, "ner_tags": tags},
                {"procedure_id": "P2", "tokens": ["Không", "có", "thực", "thể"], "ner_tags": ["O", "O", "O", "O"]},
            ],
            max_stratified=2,
            mt_sample_size=1,
        )
        self.assertEqual(len(mapped["full_test"]), 2)
        self.assertEqual(len(mapped["mt_subset_200"]), 1)
        self.assertEqual(mapped["mt_subset_200"][0]["procedure_id"], "P1")

    def test_intlawner_mapping(self):
        recs = [
            {
                "id": "il_1",
                "tokens": ["The", "International", "Court", "applied", "UN", "Charter"],
                "ner_tags": ["O", "B-COURT", "I-COURT", "O", "B-TREATY", "I-TREATY"],
            }
        ]
        out = map_intlawner_records(recs)
        self.assertEqual(len(out[0]["entities"]), 2)
        self.assertEqual(out[0]["entities"][0]["label"], "CO_QUAN")
        self.assertEqual(out[0]["entities"][1]["label"], "VAN_BAN")


if __name__ == "__main__":
    unittest.main()
