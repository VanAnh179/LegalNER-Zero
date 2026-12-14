import importlib.util
import tempfile
import unittest
from pathlib import Path

from legalner_zero.v2.data_prep import (
    bio_tokens_to_char_spans,
    is_near_duplicate,
    map_intlawner_records,
    map_pap_ner_records,
    prepare_silver_candidates,
    similarity_ratio,
    verify_silver_split,
)

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v2" / "prepare_v2_data.py"
_spec = importlib.util.spec_from_file_location("prepare_v2_data", _SCRIPT)
prepare_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare_script)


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

    def test_long_near_duplicates_are_detected(self):
        base = "Bộ Tài chính chủ trì, phối hợp với các bộ, ngành liên quan hướng dẫn việc lập dự toán kinh phí. " * 4
        other = base.replace("Tài chính", "Xây dựng", 1)
        self.assertGreaterEqual(similarity_ratio(base, other), 0.95)
        self.assertTrue(is_near_duplicate(other, [" ".join(base.split()).casefold()], 0.85))

    def test_copy_of_a_test_domain_document_is_blocked_and_split_has_no_duplicates(self):
        def row(doc, domain, i, text):
            return {"segment_id": f"{doc}:S{i}", "sample_id": doc, "domain": domain, "kind": "body", "start": i,
                    "text": text, "en_text": "x"}

        shared = ["Chính phủ quy định chi tiết việc đăng ký giao dịch nhà ở.",
                  "Ủy ban nhân dân cấp tỉnh công bố danh mục dự án hằng năm."]
        boiler = "Nghị định này có hiệu lực thi hành kể từ ngày ký ban hành."
        rows = [row("a", "Thu_tuc_to_tung", i, t) for i, t in enumerate(shared)]
        rows += [row("b", "Quyen_dan_su", i, t) for i, t in enumerate(shared)]
        rows += [row("c", "Lao_dong", 0, boiler), row("c", "Lao_dong", 1, "Người lao động được nghỉ phép hằng năm theo hợp đồng.")]
        rows += [row("d", "Lao_dong", 0, boiler), row("d", "Lao_dong", 1, "Bộ Y tế ban hành danh mục bệnh nghề nghiệp được bảo hiểm.")]
        train, dev, stats = prepare_silver_candidates(rows, [], target_train=10, target_dev=1)
        self.assertEqual(stats["skipped_copy_of_test_domain_document"], 2)
        self.assertNotIn("b", {r["sample_id"] for r in train + dev})
        self.assertEqual(sum(r["text"] == boiler for r in train + dev), 1)
        self.assertFalse(any(verify_silver_split(train, dev, []).values()))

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

    def test_intlawner_native_schema(self):
        text = "Under the Charter and resolution 986 (1995), see Article 5 and Foo v. Bar."
        def span(sub, label):
            start = text.index(sub)
            return {"start": start, "end": start + len(sub), "text": sub, "labels": [label]}
        recs = [
            {"sent_id": "a1", "corpus": "UNSC", "text": text, "label": [
                span("the Charter", "IL_TREATY"),
                span("resolution 986 (1995)", "IL_RESOLUTION"),
                span("Article 5", "IL_PROVISION"),
                span("Foo v. Bar", "IL_CASE_CITATION"),
            ]},
            {"sent_id": "a2", "corpus": "ECtHR", "text": "No reference here."},
        ]
        out = map_intlawner_records(recs)
        self.assertEqual([e["text"] for e in out[0]["entities"]], ["the Charter", "resolution 986 (1995)"])
        self.assertTrue(all(e["label"] == "VAN_BAN" for e in out[0]["entities"]))
        self.assertEqual(out[0]["segment_id"], "a1")
        self.assertEqual(out[0]["corpus"], "UNSC")
        self.assertEqual(out[1]["entities"], [])

    def test_read_pap_ner_conll_uses_first_ner_column_and_splits_underscores(self):
        conll = (
            "Ủy_ban N B-NP B-CQ O\n"
            "nhân_dân N I-NP I-CQ O\n"
            "ban_hành V B-VP O O\n"
            "Luật N B-NP B-VBPL B-ĐT\n"
            "\n"
            "\n"
            "Không N B-NP O O\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.txt"
            path.write_text(conll, encoding="utf-8")
            recs = prepare_script.read_pap_ner_conll(path)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["tokens"][0], "Ủy ban")
        self.assertEqual(recs[0]["ner_tags"], ["B-CQ", "I-CQ", "O", "B-VBPL"])
        mapped = map_pap_ner_records(recs, max_stratified=2, mt_sample_size=1)
        ents = mapped["full_test"][0]["entities"]
        self.assertEqual([(e["text"], e["label"]) for e in ents], [("Ủy ban nhân dân", "CO_QUAN"), ("Luật", "VAN_BAN")])
        stats = prepare_script._entity_stats(mapped["full_test"])
        self.assertEqual(stats["sentences"], 2)
        self.assertEqual(stats["entities"], {"CO_QUAN": 1, "VAN_BAN": 1, "total": 2})


if __name__ == "__main__":
    unittest.main()
