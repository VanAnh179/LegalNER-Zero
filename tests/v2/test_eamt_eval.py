import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from legalner_zero.v2.eamt_eval import (
    TermMemory,
    code_in,
    comet_system,
    contains_term,
    decr,
    epr,
    evaluate,
    harmonic_mean,
    m_eta,
    normalize_code,
    normalize_en,
    prepare_records,
)

ROOT = Path(__file__).resolve().parents[2]
CQ, VB = "CO_QUAN", "VAN_BAN"


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _ent(src, phrase, label, **extra):
    start = src.index(phrase)
    return {"start": start, "end": start + len(phrase), "label": label, **extra}


def _row(seg_id, src, hyp, entities, ref=None):
    return {"segment_id": seg_id, "src": src, "hyp": hyp, "entities": entities, **({"ref": ref} if ref else {})}


MEMORY = TermMemory.from_rows([
    {"vi": "Bộ Tư pháp", "en": "Ministry of Justice", "label": CQ, "frequency": 9, "en_kind": "translation",
     "preferred": True},
    {"vi": "Bộ Tư pháp", "en": "Justice Ministry", "label": CQ, "frequency": 1, "en_kind": "translation",
     "preferred": False},
    {"vi": "Nghị định số 99/2013/NĐ-CP", "en": "99/2013/NĐ-CP", "label": VB, "frequency": 3, "en_kind": "code_only"},
])


class MatchingTest(unittest.TestCase):
    def test_term_match_is_case_insensitive_and_on_word_boundaries(self):
        hyp = normalize_en("The  MINISTRY of Justice’s decision")
        self.assertTrue(contains_term(hyp, "Ministry of Justice"))
        self.assertFalse(contains_term(normalize_en("Ministry of Justices"), "Ministry of Justice"))

    def test_code_match_ignores_d_bar_case_and_spaces_but_not_digits(self):
        hyp = normalize_code("Decree No. 99/2013/ND - CP dated")
        self.assertTrue(code_in(hyp, normalize_code("99/2013/NĐ-CP")))
        self.assertFalse(code_in(normalize_code("Decree 199/2013/ND-CP"), normalize_code("99/2013/NĐ-CP")))

    def test_term_memory_orders_preferred_first_and_skips_number_only_pairs(self):
        self.assertEqual(MEMORY.translations("Bộ Tư\n pháp", CQ), ["Ministry of Justice", "Justice Ministry"])
        self.assertEqual(MEMORY.translations("Nghị định số 99/2013/NĐ-CP", VB), [])
        self.assertEqual(len(MEMORY), 1)


class AcronymRuleTest(unittest.TestCase):
    ROWS = [
        {"vi": "Ủy ban nhân dân cấp tỉnh", "en": "provincial People's Committee", "label": CQ, "preferred": True},
        {"vi": "Tòa án nhân dân tối cao", "en": "Supreme People's Court", "label": CQ, "preferred": True},
        {"vi": "Tòa án nhân dân", "en": "People's Court", "label": CQ, "preferred": True},
    ]

    def test_rule_is_off_by_default_so_earlier_scores_do_not_move(self):
        mem = TermMemory.from_rows(self.ROWS)
        self.assertEqual(mem.translations("UBND cấp tỉnh", CQ), [])
        self.assertEqual(mem.translations("VCCI", CQ), [])

    def test_leading_vi_acronyms_expand_and_untranslated_acronyms_are_not_preserved(self):
        mem = TermMemory.from_rows(self.ROWS, acronym_rule=True)
        self.assertEqual(mem.translations("UBND cấp tỉnh", CQ), ["provincial People's Committee"])
        self.assertEqual(mem.translations("TANDTC", CQ), ["Supreme People's Court"])
        self.assertEqual(mem.translations("TAND", CQ), ["People's Court"])
        src = "Gửi TANDTC."
        recs = prepare_records([_row("d:1", src, "Send to TANDTC.", [_ent(src, "TANDTC", CQ)]),
                                _row("d:2", src, "Send to the Supreme People's Court.", [_ent(src, "TANDTC", CQ)])])
        report = epr(recs, mem)
        self.assertEqual((report["all"]["preserved"], report["all"]["checkable"]), (1, 2))

    def test_international_acronyms_accept_the_acronym_or_the_english_name(self):
        mem = TermMemory.from_rows(self.ROWS, acronym_rule=True)
        src = "Ý kiến của VCCI."
        ent = [_ent(src, "VCCI", CQ)]
        for hyp in ("Opinion of VCCI.", "Opinion of the Vietnam Chamber of Commerce and Industry."):
            self.assertEqual(epr(prepare_records([_row("d:1", src, hyp, ent)]), mem)["all"]["preserved"], 1)


class PrepareRecordsTest(unittest.TestCase):
    def test_reads_pap_ner_fields_and_separate_hypotheses(self):
        src = "Bộ Tư pháp hướng dẫn."
        rows = [{"segment_id": "PAP_NER/p1:SEG_000001", "procedure_id": "p1", "text": src,
                 "entities": [_ent(src, "Bộ Tư pháp", CQ, text="Bộ Tư pháp")]}]
        recs = prepare_records(rows, {"PAP_NER/p1:SEG_000001": "The Ministry of Justice guides."})
        self.assertEqual(recs[0]["doc_id"], "p1")
        self.assertEqual(recs[0]["entities"][0]["text"], "Bộ Tư pháp")
        self.assertEqual(prepare_records([_row("Doc/7:SEG_1", src, "x", [])])[0]["doc_id"], "Doc/7")

    def test_rejects_bad_offsets_missing_hypotheses_and_orphan_hypotheses(self):
        bad = [{"segment_id": "s", "src": "abc", "hyp": "x", "entities": [{"start": 0, "end": 2, "label": CQ,
                                                                             "text": "zz"}]}]
        with self.assertRaises(ValueError):
            prepare_records(bad)
        with self.assertRaises(ValueError):
            prepare_records([{"segment_id": "s", "src": "abc", "entities": []}])
        with self.assertRaises(ValueError):
            prepare_records([_row("s", "abc", "x", [])], {"s": "x", "other": "y"})


class EntityMetricsTest(unittest.TestCase):
    def setUp(self):
        s1 = "Bộ Tư pháp và Nghị định số 99/2013/NĐ-CP."
        s2 = "Bộ Tư pháp chủ trì."
        s3 = "Bộ Tư pháp phối hợp với Sở Tư pháp."
        self.records = prepare_records([
            _row("D/1:SEG_1", s1, "The Ministry of Justice and Decree 99/2013/ND-CP.",
                 [_ent(s1, "Bộ Tư pháp", CQ, en_refs=["Ministry of Justice"]),
                  _ent(s1, "Nghị định số 99/2013/NĐ-CP", VB, en_refs=["Decree No. 99/2013/ND-CP"])]),
            _row("D/1:SEG_2", s2, "The Justice Ministry presides.",
                 [_ent(s2, "Bộ Tư pháp", CQ, en_refs=["Ministry of Justice"])]),
            _row("D/2:SEG_1", s3, "The Ministry of Justice works with the Department.",
                 [_ent(s3, "Bộ Tư pháp", CQ), _ent(s3, "Sở Tư pháp", CQ)]),
        ])

    def test_m_eta_counts_only_entities_with_references(self):
        result = m_eta(self.records)
        # "Decree No. 99/2013/ND-CP" is not in the output; the second Bộ Tư pháp uses a variant not in en_refs
        self.assertEqual((result["correct"], result["evaluated"]), (1, 3))
        self.assertAlmostEqual(result["coverage"], 3 / 5)
        self.assertEqual(result["by_label"][VB]["correct"], 0)

    def test_epr_uses_numbers_then_term_memory(self):
        result = epr(self.records, MEMORY)
        self.assertEqual(result["source:code"]["preserved"], 1)
        self.assertEqual(result["source:glossary"]["checkable"], 3)  # three Bộ Tư pháp
        self.assertEqual(result["source:unchecked"]["entities"], 1)  # Sở Tư pháp has no translation
        self.assertEqual((result["all"]["preserved"], result["all"]["checkable"]), (4, 4))
        self.assertAlmostEqual(result["all"]["coverage"], 4 / 5)

    def test_locator_checks_the_names_the_glossary_does_not_settle(self):
        asked = []
        records = self.records + prepare_records([
            _row("D/3:SEG_1", "Sở Tư pháp báo cáo.", "The Justice Department reports.",
                 [_ent("Sở Tư pháp báo cáo.", "Sở Tư pháp", CQ)]),
        ])

        def locator(items):
            asked.extend(items)
            answers = {"The Ministry of Justice works with the Department.": {
                           "status": "rejected", "en": "Ministry of Justice", "reasons": ["body_type_mismatch"]},
                       "The Justice Department reports.": {"status": "found", "en": "Justice Department"}}
            return [answers[hyp] for _, _, hyp in items]

        report = evaluate(records, MEMORY, locator=locator)
        # numbers and glossary hits (MEMORY knows "Justice Ministry") are not asked; only the two Sở Tư pháp
        self.assertEqual([vi for vi, _, _ in asked], ["Sở Tư pháp", "Sở Tư pháp"])
        name = report["epr"]["kind:name"]
        self.assertEqual((name["preserved"], name["checkable"], name["entities"]), (4, 5, 5))
        self.assertEqual((report["epr"]["source:located"]["preserved"], report["epr"]["source:located"]["checkable"]),
                         (1, 2))
        self.assertEqual((report["primary"]["epr_name"], report["primary"]["epr_name_coverage"]), (0.8, 1.0))
        self.assertEqual(report["primary"]["name_check"], "glossary+locate")
        self.assertNotIn("_located", records[2]["entities"][1])  # the caller's records are not changed

    def test_without_locator_names_without_translation_are_unchecked(self):
        report = evaluate(self.records, MEMORY)
        name = report["epr"]["kind:name"]
        self.assertEqual((name["checkable"], name["entities"]), (3, 4))
        self.assertEqual(report["primary"]["epr_name_coverage"], 0.75)
        self.assertEqual(report["primary"]["name_check"], "glossary")

    def test_decr_flags_two_renderings_in_one_document(self):
        result = decr(self.records, MEMORY)
        self.assertEqual(result["groups_repeated"], 1)  # only Bộ Tư pháp in D/1 repeats
        self.assertEqual(result["groups_consistent"], 0)
        self.assertEqual(result["strict"], 0.0)
        self.assertEqual(result["inconsistent_examples"][0]["renderings"],
                         ["ministry of justice", "justice ministry"])

    def test_decr_strict_and_resolved_differ_when_a_rendering_is_missing(self):
        src = "Bộ Tư pháp."
        recs = prepare_records([
            _row("D/9:SEG_1", src, "Ministry of Justice.", [_ent(src, "Bộ Tư pháp", CQ)]),
            _row("D/9:SEG_2", src, "Ministry of Justice.", [_ent(src, "Bộ Tư pháp", CQ)]),
            _row("D/8:SEG_1", src, "Ministry of Justice.", [_ent(src, "Bộ Tư pháp", CQ)]),
            _row("D/8:SEG_2", src, "The ministry.", [_ent(src, "Bộ Tư pháp", CQ)]),
        ])
        result = decr(recs, MEMORY)
        self.assertEqual((result["groups_evaluable"], result["groups_resolved"]), (2, 1))
        self.assertEqual((result["strict"], result["resolved"]), (0.5, 1.0))


class CometTest(unittest.TestCase):
    def test_reference_based_skips_segments_without_ref_and_qe_uses_all(self):
        recs = prepare_records([_row("a", "x", "y", [], ref="r"), _row("b", "x", "z", [])])
        seen = []

        def fake(items):
            seen.append(items)
            return [0.5] * len(items)

        self.assertEqual(comet_system(recs, fake, reference_free=False)["segments"], 1)
        self.assertEqual(seen[-1], [{"src": "x", "mt": "y", "ref": "r"}])
        self.assertEqual(comet_system(recs, fake, reference_free=True)["segments"], 2)
        self.assertNotIn("ref", seen[-1][0])
        with self.assertRaises(ValueError):
            comet_system(recs, lambda items: [0.1], reference_free=True)

    def test_ea_mt_score_is_the_harmonic_mean_of_m_eta_and_comet(self):
        self.assertAlmostEqual(harmonic_mean(0.5, 0.8), 2 * 0.4 / 1.3)
        self.assertIsNone(harmonic_mean(None, 0.8))
        src = "Bộ Tư pháp."
        recs = prepare_records([_row("D/1:SEG_1", src, "Ministry of Justice.",
                                     [_ent(src, "Bộ Tư pháp", CQ, en_refs=["Ministry of Justice"])], ref="r")])
        report = evaluate(recs, MEMORY, comet_scorer=lambda items: [0.8], comet_qe_scorer=lambda items: [0.7])
        self.assertAlmostEqual(report["ea_mt_score"], 2 * 0.8 / 1.8)
        self.assertEqual(report["comet_qe"]["score"], 0.7)


class EvalScriptTest(unittest.TestCase):
    def test_cli_with_hyp_file_glossary_and_injected_comet(self):
        script = _load_script("scripts/v2/eval_eamt.py", "eval_eamt")
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = "Bộ Tư pháp ban hành Thông tư số 01/2010/TT-BTP."
            (tmp / "src.jsonl").write_text(json.dumps({
                "segment_id": "D/1:SEG_1", "text": src, "ref": "ref",
                "entities": [_ent(src, "Bộ Tư pháp", CQ), _ent(src, "Thông tư số 01/2010/TT-BTP", VB)],
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            (tmp / "hyp.jsonl").write_text(json.dumps({
                "segment_id": "D/1:SEG_1", "translation": "The Ministry of Justice issued Circular 01/2010/TT-BTP.",
            }) + "\n", encoding="utf-8")
            (tmp / "gloss.jsonl").write_text(json.dumps({
                "vi": "Bộ Tư pháp", "en": "Ministry of Justice", "label": CQ, "frequency": 2,
                "en_kind": "translation", "preferred": True}, ensure_ascii=False) + "\n", encoding="utf-8")

            class FakeComet:
                def __init__(self, name, *, batch_size, gpus):
                    self.score = 0.9 if "qe" not in name else 0.6

                def __call__(self, items):
                    return [self.score] * len(items)

            report = script.main([
                "--input", str(tmp / "src.jsonl"), "--hyp-file", str(tmp / "hyp.jsonl"),
                "--glossary", str(tmp / "gloss.jsonl"), "--out", str(tmp / "out" / "report.json"),
                "--comet-model", "fake-da", "--comet-qe-model", "fake-qe",
            ], comet_factory=FakeComet)
            self.assertEqual(report["epr"]["all"]["score"], 1.0)
            self.assertEqual((report["primary"]["epr_code"], report["primary"]["epr_name"]), (1.0, 1.0))
            self.assertIsNone(report["primary"]["decr_strict"])
            lines = script.summary_lines(report)
            self.assertTrue(any(line.startswith("EPR numbers (primary)") for line in lines))
            self.assertEqual((report["comet"]["score"], report["comet_qe"]["score"]), (0.9, 0.6))
            self.assertNotIn("segment_scores", report["comet"])
            saved = json.loads((tmp / "out" / "report.json").read_text("utf-8"))
            self.assertEqual(saved["inputs"]["comet_model"], "fake-da")


if __name__ == "__main__":
    unittest.main()
