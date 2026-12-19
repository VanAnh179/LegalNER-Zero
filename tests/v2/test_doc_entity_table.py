import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v2" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DocEntityTableTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load("build_doc_entity_table")

    def test_links_acronym_to_full_name_and_locks_single_glossary_translation(self):
        with TemporaryDirectory() as tmp:
            gl_path = Path(tmp) / "glossary.jsonl"
            gl_path.write_text(
                "\n".join(
                    [
                        json.dumps({"vi": "Ủy ban nhân dân", "en": "People's Committee", "label": "CO_QUAN", "frequency": 25, "en_kind": "translation", "preferred": True}),
                        json.dumps({"vi": "Bộ Tài chính", "en": "Ministry of Finance", "label": "CO_QUAN", "frequency": 40, "en_kind": "translation", "preferred": True}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            glossary = self.mod.load_clean_glossary(gl_path)

        preds = [
            {
                "segment_id": "DocA:S1",
                "sample_id": "DocA",
                "text": "Ủy ban nhân dân (UBND) phối hợp Bộ Tài chính thực hiện Thông tư số 12/2021/TT-BTC.",
                "entities": [
                    {"start": 0, "end": 15, "text": "Ủy ban nhân dân", "label": "CO_QUAN"},
                    {"start": 17, "end": 21, "text": "UBND", "label": "CO_QUAN"},
                    {"start": 32, "end": 44, "text": "Bộ Tài chính", "label": "CO_QUAN"},
                    {"start": 55, "end": 81, "text": "Thông tư số 12/2021/TT-BTC", "label": "VAN_BAN"},
                ],
            },
            {
                "segment_id": "DocA:S2",
                "sample_id": "DocA",
                "text": "UBND báo cáo kết quả.",
                "entities": [{"start": 0, "end": 4, "text": "UBND", "label": "CO_QUAN"}],
            },
        ]
        table, summary = self.mod.build_document_entity_table(preds, glossary)
        by_vi = {(r["canonical_vi"], r["label"]): r for r in table}
        self.assertIn(("Ủy ban nhân dân", "CO_QUAN"), by_vi)
        ubnd_row = by_vi[("Ủy ban nhân dân", "CO_QUAN")]
        self.assertEqual(ubnd_row["count"], 3)
        self.assertEqual(ubnd_row["linked_acronyms"], ["UBND"])
        self.assertEqual(ubnd_row["locked_en"], "People's Committee")
        self.assertEqual(ubnd_row["match_source"], "glossary_exact")
        self.assertEqual(by_vi[("Thông tư số 12/2021/TT-BTC", "VAN_BAN")]["locked_en"], "12/2021/TT-BTC")
        self.assertEqual(summary["acronym_links_merged"], 1)

    def test_expands_leading_acronym_and_matches_yearless_doc_codes(self):
        with TemporaryDirectory() as tmp:
            gl_path = Path(tmp) / "glossary.jsonl"
            gl_path.write_text(
                json.dumps(
                    {
                        "vi": "Ủy ban nhân dân cấp tỉnh",
                        "en": "Provincial People's Committee",
                        "label": "CO_QUAN",
                        "frequency": 31,
                        "en_kind": "translation",
                        "preferred": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            glossary = self.mod.load_clean_glossary(gl_path)

        preds = [
            {
                "segment_id": "DocB:S1",
                "sample_id": "DocB",
                "text": "ubnd cấp tỉnh triển khai Chỉ thị 11/CT-TTg và Nghị quyết số 26-NQ/TW.",
                "entities": [
                    {"start": 0, "end": 13, "text": "ubnd cấp tỉnh", "label": "CO_QUAN"},
                    {"start": 25, "end": 42, "text": "Chỉ thị 11/CT-TTg", "label": "VAN_BAN"},
                    {"start": 46, "end": 68, "text": "Nghị quyết số 26-NQ/TW", "label": "VAN_BAN"},
                ],
            }
        ]
        table, _ = self.mod.build_document_entity_table(preds, glossary)
        by_vi = {(r["canonical_vi"], r["label"]): r for r in table}
        self.assertEqual(by_vi[("ubnd cấp tỉnh", "CO_QUAN")]["locked_en"], "Provincial People's Committee")
        self.assertEqual(by_vi[("ubnd cấp tỉnh", "CO_QUAN")]["match_source"], "glossary_via_standard_acronym")
        self.assertEqual(by_vi[("Chỉ thị 11/CT-TTg", "VAN_BAN")]["locked_en"], "11/CT-TTg")
        self.assertEqual(by_vi[("Nghị quyết số 26-NQ/TW", "VAN_BAN")]["locked_en"], "26-NQ/TW")

    def test_normalizes_vi_tone_placement_and_space_before_comma(self):
        with TemporaryDirectory() as tmp:
            gl_path = Path(tmp) / "glossary.jsonl"
            gl_path.write_text(
                json.dumps(
                    {
                        "vi": "Bộ Văn hóa, Thể thao và Du lịch",
                        "en": "Ministry of Culture, Sports and Tourism",
                        "label": "CO_QUAN",
                        "frequency": 12,
                        "en_kind": "translation",
                        "preferred": True,
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            glossary = self.mod.load_clean_glossary(gl_path)

        preds = [
            {
                "segment_id": "DocC:S1",
                "sample_id": "DocC",
                "text": "bộ văn hoá , thể thao và du lịch phối hợp với Bộ Văn hóa, Thể thao và Du lịch.",
                "entities": [
                    {"start": 0, "end": 32, "text": "bộ văn hoá , thể thao và du lịch", "label": "CO_QUAN"},
                    {"start": 46, "end": 77, "text": "Bộ Văn hóa, Thể thao và Du lịch", "label": "CO_QUAN"},
                ],
            }
        ]
        table, _ = self.mod.build_document_entity_table(preds, glossary)
        self.assertEqual(len(table), 1)
        self.assertEqual(table[0]["count"], 2)
        self.assertEqual(table[0]["locked_en"], "Ministry of Culture, Sports and Tourism")
        self.assertEqual(table[0]["match_source"], "glossary_exact")


if __name__ == "__main__":
    unittest.main()
