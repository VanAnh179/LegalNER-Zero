import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from legalner_zero.v2.glossary_clean import (
    clean_glossary,
    context_violations,
    en_is_code_only,
    en_violations,
    index_occurrences,
    merge_pairs,
    primary_reason,
    v9_vi_violation,
    view3_violation,
)

ROOT = Path(__file__).resolve().parents[2]
CQ, VB = "CO_QUAN", "VAN_BAN"


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _pair(vi, en, label=CQ, freq=1):
    return {"vi": vi, "en": en, "label": label, "frequency": freq}


class EnCodeOnlyTest(unittest.TestCase):
    def test_bare_number_and_numbered_forms_are_code_only(self):
        for en in ("67/2020/QH14", "126/2021/NĐ-CP", "No. 15/2012/QH13", "Number: 01/2010/TT-BTP"):
            self.assertTrue(en_is_code_only(en), en)

    def test_translations_are_not_code_only(self):
        for en in ("Decree No. 126/2021/ND-CP", "Ministry of Justice", "Criminal Code 2015"):
            self.assertFalse(en_is_code_only(en), en)


class VietnameseRulesTest(unittest.TestCase):
    def test_view3_keeps_a_proper_name_and_rejects_a_generic_one(self):
        self.assertIsNone(view3_violation("Bộ Tư pháp", CQ))
        self.assertTrue(view3_violation("cơ quan có thẩm quyền", CQ).startswith("view3:"))

    def test_v9_rules_cite_their_clause(self):
        cases = {
            ("Trưởng Công an cấp xã", CQ): "v9:title_only",
            ("Đồn trưởng đồn biên phòng", CQ): "v9:title_only",
            ("Viện kiểm sát cùng cấp", CQ): "v9:relative_or_generic",
            ("Bộ, ngành có liên quan", CQ): "v9:relative_or_generic",
            ("Văn phòng công chứng", CQ): "v9:not_state_body",
            ("Ban quản lý khu công nghiệp", CQ): "v9:bare_type_or_sector",
            ("Công an", CQ): "v9:bare_type_or_sector",
            ("Thông tư số:            /2022/TT-BVHTTDL", VB): "v9:blank_form_number",
        }
        for (vi, label), reason in cases.items():
            self.assertEqual(v9_vi_violation(vi, label), reason, vi)

    def test_v9_rules_keep_system_names_and_levels(self):
        for vi in ("Chính phủ", "Tòa án nhân dân", "Công an cấp xã", "Ủy ban nhân dân các cấp",
                   "Ban quản lý khu công nghiệp tỉnh Bắc Ninh", "Cảnh sát biển", "Bộ Tư pháp"):
            self.assertIsNone(v9_vi_violation(vi, CQ), vi)
        self.assertIsNone(v9_vi_violation("Thông tư số 01/2010/TT-BTP", VB))


class EnglishRulesTest(unittest.TestCase):
    def test_title_leak_index_leak_type_and_number(self):
        self.assertEqual(en_violations("Chính phủ", "Prime Minister", CQ), ["en:title_leak"])
        self.assertEqual(en_violations("Bộ luật hình sự", "Article 33 of the Criminal Code", VB), ["en:index_leak"])
        self.assertEqual(
            en_violations("Pháp lệnh Xử lý vi phạm hành chính", "Law on Handling Administrative Violations", VB),
            ["en:doc_type_mismatch"],
        )
        self.assertEqual(en_violations("Quyết định số 595-TTg", "Decision", VB), ["en:number_missing"])

    def test_good_translations_pass(self):
        self.assertEqual(en_violations("Bộ Tư pháp", "Ministry of Justice", CQ), [])
        self.assertEqual(en_violations("Thanh tra Chính phủ", "Government Inspectorate", CQ), [])
        self.assertEqual(en_violations("Pháp lệnh Xử lý vi phạm hành chính", "Ordinance on Handling ...", VB), [])
        self.assertEqual(en_violations("Nghị định thư Madrid", "Madrid Protocol", VB), [])
        # an issue date is not a document number; the EN may leave it out
        self.assertEqual(en_violations("Luật Đất đai ngày 29 tháng 11 năm 2013", "Land Law", VB), [])
        self.assertEqual(en_violations("Nghị định số 126/2021/NĐ-CP", "126/2021/NĐ-CP", VB), [])


class ContextRulesTest(unittest.TestCase):
    def _occ(self, before, after):
        return [{"before": before, "after": after, "split": "train", "segment_id": "s"}]

    def test_abbreviation_inside_a_document_code(self):
        self.assertEqual(
            context_violations("BTP", CQ, self._occ("01/2011/TTLT-BCA-", "-BLĐTBXH"), set()),
            ["context:code_fragment"],
        )
        self.assertEqual(context_violations("UBND", CQ, self._occ("Chủ tịch ", " tỉnh"), set()), [])

    def test_name_cut_at_a_hard_line_break(self):
        known = {"bộ tư pháp", "bộ tư lệnh cảnh sát biển việt nam"}
        self.assertEqual(
            context_violations("Bộ Tư", CQ, self._occ("với ", "\n  pháp xây dựng"), known),
            ["context:cut_at_line_break"],
        )
        # the bigram "Việt Nam" occurs inside a known name
        self.assertEqual(
            context_violations("Cục Hàng không Việt", CQ, self._occ("", "\n  Nam xử phạt"), known),
            ["context:cut_at_line_break"],
        )
        # a complete name followed by a wrapped sentence, a paragraph break, or a number-final reference
        self.assertEqual(context_violations("Bộ Tư pháp", CQ, self._occ("", "\n  có trách nhiệm"), known), [])
        self.assertEqual(context_violations("Bộ Tư", CQ, self._occ("", "\n\n  pháp"), known), [])
        self.assertEqual(
            context_violations("Nghị định số 55/2018/NĐ-CP", VB, self._occ("", "\n  ngày 16"), known), []
        )

    def test_every_occurrence_must_be_cut(self):
        occ = self._occ("", "\n  pháp") + self._occ("", " có")
        self.assertEqual(context_violations("Bộ Tư", CQ, occ, {"bộ tư pháp"}), [])

    def test_index_occurrences_reads_the_source_around_each_entity(self):
        document = "Theo Bộ Tư\n  pháp và Bộ Công an."
        rows = [{
            "segment_id": "d:SEG_1", "split": "train", "text": "Theo Bộ Tư",
            "entities": [{"start": 5, "end": 10, "text": "Bộ Tư", "label": CQ, "bilingual_matched": True,
                          "en_gloss": "Ministry"}],
        }]
        occ, known = index_occurrences(rows, {"d:SEG_1": (document, 0)})
        self.assertEqual(occ[("Bộ Tư", "Ministry", CQ)][0]["after"], "\n  pháp và Bộ Công an.")
        self.assertIn("bộ tư", known)
        with self.assertRaises(ValueError):
            index_occurrences(rows, {"d:SEG_1": ("Khác hẳn", 0)})


class CleanGlossaryTest(unittest.TestCase):
    def test_merge_whitespace_case_and_tone_variants(self):
        merged = merge_pairs([
            _pair("Bộ Tư pháp", "Ministry of Justice", freq=3),
            _pair("Bộ Tư\n  pháp", "Ministry of Justice", freq=2),
            _pair("Uỷ ban nhân dân", "People's Committee", freq=1),
            _pair("Ủy ban nhân dân", "people's committee", freq=4),
        ])
        by_vi = {m["vi"]: m for m in merged}
        self.assertEqual(by_vi["Bộ Tư pháp"]["frequency"], 5)
        self.assertEqual(by_vi["Ủy ban nhân dân"]["frequency"], 5)
        self.assertEqual(by_vi["Ủy ban nhân dân"]["en"], "people's committee")

    def test_frequency_one_code_only_is_dropped_after_merging(self):
        kept, dropped = clean_glossary([
            _pair("Nghị định số 21/2003/NĐ-CP", "21/2003/NĐ-CP", VB, 1),
            _pair("Nghị định số 99/2013/NĐ-CP", "99/2013/NĐ-CP", VB, 1),
            _pair("Nghị định số  99/2013/NĐ-CP", "99/2013/NĐ-CP", VB, 1),
            _pair("Luật số 67/2020/QH14", "67/2020/QH14", VB, 5),
        ])
        self.assertEqual([p["vi"] for p in dropped], ["Nghị định số 21/2003/NĐ-CP"])
        self.assertEqual(dropped[0]["reasons"], ["freq1_en_code_only"])
        self.assertEqual({p["en_kind"] for p in kept}, {"code_only"})
        self.assertEqual(len(kept), 2)

    def test_preferred_translation_and_en_switch(self):
        rows = [
            _pair("Chính phủ", "Government", freq=33),
            _pair("Chính phủ", "Government of Vietnam", freq=23),
            _pair("Chính phủ", "Prime Minister", freq=14),
        ]
        kept, dropped = clean_glossary(rows)
        self.assertEqual([p["en"] for p in kept if p["preferred"]], ["Government"])
        self.assertEqual({p["en_alternatives"] for p in kept}, {2})
        self.assertEqual([p["en"] for p in dropped], ["Prime Minister"])
        kept_all, dropped_all = clean_glossary(rows, drop_en_violations=False)
        self.assertEqual((len(kept_all), len(dropped_all)), (3, 0))
        self.assertIn("en:title_leak", next(p for p in kept_all if p["en"] == "Prime Minister")["reasons"])

    def test_primary_reason_follows_stage_order(self):
        self.assertEqual(primary_reason(["en:title_leak", "v9:title_only"]), "v9:title_only")
        self.assertEqual(primary_reason(["freq1_en_code_only", "v9:blank_form_number"]), "v9:blank_form_number")


class CleanScriptTest(unittest.TestCase):
    def test_script_writes_clean_dropped_stats_and_report(self):
        script = _load_script("scripts/v2/clean_dynamic_glossary.py", "clean_dynamic_glossary")
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            glossary = tmp / "dynamic_glossary_train.jsonl"
            rows = [
                _pair("Bộ Tư pháp", "Ministry of Justice", freq=2),
                _pair("Văn phòng công chứng", "Notary Public Office", freq=2),
                _pair("Nghị định số 21/2003/NĐ-CP", "21/2003/NĐ-CP", VB, 1),
            ]
            glossary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            audit = tmp / "audit.jsonl"
            audit.write_text(json.dumps({**rows[1], "verdict": "Lỗi VI"}, ensure_ascii=False) + "\n", encoding="utf-8")
            stats = script.main(["--glossary", str(glossary), "--audit", str(audit), "--out-dir", str(tmp / "out")])
            self.assertEqual((stats["kept_pairs"], stats["dropped_pairs"]), (1, 2))
            self.assertEqual(stats["audit_30"], {"Lỗi VI": {"dropped": 1}})
            clean = [json.loads(l) for l in (tmp / "out" / "dynamic_glossary_clean.jsonl").read_text("utf-8").splitlines()]
            self.assertEqual(clean[0]["vi"], "Bộ Tư pháp")
            self.assertNotIn("reasons", clean[0])
            self.assertTrue((tmp / "out" / "glossary_clean_report.md").read_text("utf-8").startswith("# Glossary"))


if __name__ == "__main__":
    unittest.main()
