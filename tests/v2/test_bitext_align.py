import importlib.util
import unittest

from legalner_zero.v2.bitext_align import AlignedDocument, Bead, Unit, split_units
from legalner_zero.v2.en_span_finder import (
    NerSpanFinder,
    clean_en_span,
    content_key,
    fused_title_body,
    _head_candidates,
    levels_en,
    levels_vi,
    parse_llm_answer,
    place_names,
    prompt_for_llm,
    verify_pair,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
CQ, VB = "CO_QUAN", "VAN_BAN"


class SplitUnitsTest(unittest.TestCase):
    def test_joins_hard_wraps_and_keeps_offsets(self):
        doc = "Điều 1. Phạm vi\n\n  Bộ Tư\n  pháp hướng dẫn. Sở Tư pháp thực hiện.\n\n  a) Mục một;\n  b) Mục hai."
        units = split_units(doc)
        self.assertEqual([u.text for u in units], [
            "Điều 1. Phạm vi", "Bộ Tư pháp hướng dẫn.", "Sở Tư pháp thực hiện.", "a) Mục một;", "b) Mục hai.",
        ])
        for u in units:
            self.assertEqual(" ".join(doc[u.start:u.end].split()), u.text)

    def test_markers_and_abbreviations_do_not_split(self):
        self.assertEqual([u.text for u in split_units("2. Tuân theo quy tắc.")], ["2. Tuân theo quy tắc."])
        self.assertEqual([u.text for u in split_units("Pursuant to Decree No. 15/2012/ND-CP.")],
                         ["Pursuant to Decree No. 15/2012/ND-CP."])
        self.assertEqual(len(split_units("Article 3. Scope. The law applies.")), 2)


class AlignedDocumentTest(unittest.TestCase):
    def test_en_for_span_joins_the_beads_of_the_units_holding_the_span(self):
        vi = [Unit(0, 10, "a"), Unit(11, 20, "b"), Unit(21, 30, "c")]
        en = [Unit(0, 5, "A"), Unit(6, 9, "B1"), Unit(10, 12, "B2"), Unit(13, 15, "C")]
        doc = AlignedDocument(vi, en, [Bead((0,), (0,), 0.9), Bead((1,), (1, 2), 0.8), Bead((2,), (), 0.0)])
        self.assertEqual(doc.en_for_span(12, 15)[:2], ("B1 B2", 0.8))
        self.assertEqual(doc.en_for_span(5, 15)[0], "A B1 B2")
        self.assertIsNone(doc.en_for_span(22, 25))  # skipped sentence
        self.assertIsNone(doc.en_for_span(10, 11))  # between units


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class AlignTest(unittest.TestCase):
    def test_recovers_one_to_one_and_merges(self):
        import numpy as np
        from legalner_zero.v2.bitext_align import align

        rng = np.random.default_rng(0)
        base = rng.normal(size=(5, 16))
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        vi = base[[0, 1, 2, 3, 4]]
        merged = base[2] + base[3]
        en = np.stack([base[0], base[1], merged / np.linalg.norm(merged), base[4]])
        # VI 2 and 3 are one EN sentence: a 2-1 bead
        beads = align(vi, en, band=10)
        self.assertEqual([(b.vi, b.en) for b in beads], [((0,), (0,)), ((1,), (1,)), ((2, 3), (2,)), ((4,), (3,))])


class VerifyPairTest(unittest.TestCase):
    def test_levels_places_codes_types_and_titles(self):
        self.assertEqual(levels_vi("Ủy ban nhân dân cấp tỉnh"), {"province"})
        self.assertEqual(levels_en("Supreme People's Court"), {"supreme"})
        self.assertEqual(place_names("Ủy ban nhân dân tỉnh Đồng Nai"), ["dong", "nai"])
        self.assertEqual(verify_pair("Ủy ban nhân dân cấp tỉnh", CQ, "Provincial People's Committee"), [])
        self.assertEqual(verify_pair("Ủy ban nhân dân cấp tỉnh", CQ, "District People's Committee"), ["level_mismatch"])
        self.assertEqual(verify_pair("Ủy ban nhân dân", CQ, "Provincial People's Committee"), ["level_mismatch"])
        self.assertEqual(verify_pair("Sở Tư pháp tỉnh Nam Định", CQ, "Provincial Department of Justice"),
                         ["place_missing"])
        self.assertEqual(verify_pair("Chính phủ", CQ, "Prime Minister"), ["body_type_mismatch", "title_leak"])
        self.assertEqual(verify_pair("Nghị định số 99/2013/NĐ-CP", VB, "Decree No. 99/2013/ND-CP"), [])
        self.assertEqual(verify_pair("Nghị định số 99/2013/NĐ-CP", VB, "Decree No. 9/2013/ND-CP"), ["code_mismatch"])
        self.assertEqual(verify_pair("Pháp lệnh Xử lý vi phạm hành chính", VB, "Law on Handling Violations"),
                         ["doc_type_mismatch"])

    def test_society_and_centrally_run_are_not_levels(self):
        self.assertEqual(levels_vi("Cục Cảnh sát quản lý hành chính về trật tự xã hội"), set())
        self.assertEqual(levels_vi("Bộ Lao động - Thương binh và Xã hội"), set())
        self.assertEqual(levels_vi("Ủy ban nhân dân tỉnh, thành phố trực thuộc trung ương"), {"province"})
        self.assertEqual(levels_en("People's Committees of provinces and centrally run cities"), {"province"})
        self.assertEqual(levels_vi("Ban Chấp hành Trung ương Đảng"), {"central"})
        self.assertEqual(
            verify_pair("Bộ Lao động - Thương binh và Xã hội", CQ, "Ministry of Labor, War Invalids and Social Affairs"), []
        )

    def test_en_may_add_only_a_level_the_vi_name_implies(self):
        self.assertEqual(verify_pair("Sở Y tế", CQ, "Department of Health of province"), [])
        self.assertEqual(verify_pair("Ủy ban nhân dân cấp xã", CQ, "communal People’s Committee"), [])
        self.assertEqual(verify_pair("Sở Y tế", CQ, "District Health Office"), ["level_mismatch"])
        self.assertEqual(verify_pair("Ủy ban nhân dân cấp xã", CQ, "provincial People's Committees"), ["level_mismatch"])

    def test_body_type_must_match_the_vi_head(self):
        self.assertEqual(verify_pair("Sở Tư pháp", CQ, "Ministry of Justice"), ["body_type_mismatch"])
        self.assertEqual(verify_pair("Sở Tư pháp", CQ, "provincial/municipal Justice Services"), [])
        self.assertEqual(verify_pair("Cơ quan Ngoại giao, Lãnh sự", CQ, "Ministry of Foreign Affairs"),
                         ["body_type_mismatch"])
        self.assertEqual(verify_pair("Viện kiểm sát nhân dân", CQ, "People's Procuracy"), [])
        self.assertEqual(verify_pair("Bộ đội Biên phòng", CQ, "border guard"), [])
        self.assertEqual(verify_pair("Bộ Tư lệnh Bộ đội biên phòng", CQ, "Border Guard High Command"), [])
        self.assertEqual(verify_pair("Tổng cục Hải quan", CQ, "General Department of Vietnam Customs"), [])
        self.assertEqual(verify_pair("Văn phòng công chứng", CQ, "private notary office"), [])

    def test_clean_en_span(self):
        self.assertEqual(clean_en_span(" the Ministry of Justice, "), "Ministry of Justice")


class NerSpanFinderTest(unittest.TestCase):
    def test_picks_the_most_similar_candidate_of_the_same_label_and_verifies_it(self):
        vectors = {"Bộ Tư pháp": (1.0, 0.0), "Ministry of Justice": (0.9, 0.1), "Ministry of Finance": (0.2, 0.9),
                   "Decree 5": (0.0, 1.0), "Chính phủ": (0.0, 1.0), "Prime Minister": (0.1, 0.95)}
        en_text = "The Ministry of Justice and the Ministry of Finance apply Decree 5."

        def ner(text):
            out = []
            for phrase, label in (("Ministry of Justice", CQ), ("Ministry of Finance", CQ), ("Decree 5", VB),
                                  ("Prime Minister", CQ)):
                k = text.find(phrase)
                if k >= 0:
                    out.append({"start": k, "end": k + len(phrase), "text": phrase, "label": label, "score": 0.9})
            return out

        finder = NerSpanFinder(ner, lambda texts: [vectors.get(t, (0.0, 0.0)) for t in texts])
        found, rejected, none, empty = finder.find_many([
            ("Bộ Tư pháp", CQ, en_text),
            ("Chính phủ", CQ, "The Prime Minister decides."),
            ("Bộ Tư pháp", CQ, "Nothing here."),
            ("Bộ Tư pháp", CQ, ""),
        ])
        # 2 from NER + 2 bare "Ministry" heads (the head phrases equal to NER spans are not repeated)
        self.assertEqual((found.status, found.en, found.candidates), ("found", "Ministry of Justice", 4))
        self.assertEqual((rejected.status, rejected.reasons), ("rejected", ["body_type_mismatch", "title_leak"]))
        self.assertEqual(none.status, "no_candidate")
        self.assertEqual(empty.status, "no_en_text")

    def test_takes_the_most_similar_candidate_that_passes_the_checks(self):
        vectors = {"Bộ đội Biên phòng": (1.0, 0.0), "Marine Police": (0.95, 0.05), "Border Guard": (0.9, 0.1)}
        finder = NerSpanFinder(lambda text: [], lambda texts: [vectors.get(t, (0.0, 0.0)) for t in texts])
        (res,) = finder.find_many([("Bộ đội Biên phòng", CQ, "competent persons of Border Guard, Marine Police")])
        self.assertEqual((res.status, res.en), ("found", "Border Guard"))

    def test_contrast_rejects_a_phrase_closer_to_another_entity(self):
        vectors = {"Bộ Tư pháp": (1.0, 0.0, 0.0), "Ministry of Finance": (0.6, 0.8, 0.0),
                   "Bộ Tài chính": (0.55, 0.83, 0.0), "Bộ Tư pháp Việt Nam": (0.6, 0.8, 0.0)}
        embed = lambda texts: [vectors.get(t, (0.0, 0.0, 1.0)) for t in texts]  # noqa: E731
        ner = lambda text: [{"start": 4, "end": 23, "text": "Ministry of Finance", "label": CQ, "score": 0.9}]  # noqa: E731
        plain = NerSpanFinder(ner, embed)
        contrast = NerSpanFinder(ner, embed, contrast=[("Bộ Tài chính", CQ), ("Bộ Tư pháp Việt Nam", CQ)])
        item = [("Bộ Tư pháp", CQ, "The Ministry of Finance decides.")]
        self.assertEqual(plain.find_many(item)[0].status, "found")  # rules alone: a ministry is a ministry
        res = contrast.find_many(item)[0]
        self.assertEqual((res.status, res.reasons), ("rejected", ["closer_to_other_entity"]))
        # "Bộ Tư pháp Việt Nam" has the same content words as "Bộ Tư pháp" once "Việt Nam" is dropped: not a rival
        self.assertEqual(content_key("Bộ Tư pháp Việt Nam"), content_key("Bộ Tư pháp"))

    def test_head_word_candidates_cover_what_ner_misses(self):
        def texts(vi, en, label=CQ):
            return sorted({c["text"] for c in _head_candidates(vi, en, label)})

        self.assertEqual(texts("Chính phủ", "handled under the Government’s Decree No. 157/2013/ND-CP"), ["Government"])
        self.assertIn("commune-level People’s Committee",
                      texts("Ủy ban nhân dân cấp xã", "report to the President of the commune-level People’s Committee;"))
        self.assertIn("Police Department for Administrative Management of Social Order",
                      texts("Cục Cảnh sát quản lý hành chính về trật tự xã hội",
                            "(through the Police Department for Administrative Management of Social Order) for"))
        self.assertIn("People's Public Security Forces",
                      texts("Công an nhân dân", "the People's Army and People's Public Security Forces;"))
        self.assertEqual(texts("Chính phủ", "Pursuant to Decree 5"), [])  # head absent
        self.assertIn("Criminal Code", texts("Bộ luật hình sự", "of the Criminal Code and Article 58", VB))
        doc = sorted({c["text"] for c in _head_candidates(
            "Hiến pháp năm 1992", "Pursuant to the 1992 Constitution of the Socialist Republic of Vietnam amended by",
            "VAN_BAN")})
        self.assertIn("1992 Constitution of the Socialist Republic of Vietnam", doc)
        self.assertNotIn("1992 Constitution of the Socialist Republic of Vietnam amended", doc)

    def test_head_only_translation_names_nothing(self):
        self.assertEqual(verify_pair("Bộ Thủy lợi", CQ, "Ministry"), ["head_only"])
        self.assertEqual(verify_pair("Bộ luật hình sự", VB, "Code"), ["head_only"])
        for vi, label, en in (("Chính phủ", CQ, "Government"), ("Ủy ban nhân dân", CQ, "People's Committee"),
                              ("Kho bạc Nhà nước", CQ, "State Treasury"), ("Bộ luật hình sự", VB, "Criminal Code")):
            self.assertEqual(verify_pair(vi, label, en), [], (vi, en))

    def test_vietnamese_text_and_titles_inside_the_phrase(self):
        self.assertEqual(verify_pair("Department of Justice", CQ, "Sở Tư pháp"), ["not_english"])
        self.assertIn("title_leak", verify_pair("Đội nghiệp vụ Cảnh sát biển", CQ,
                                                "Team leaders of professional teams of Marine Police"))
        self.assertEqual(verify_pair("Văn phòng Chủ tịch nước", CQ, "Office of the President"), [])

    def test_fused_title_names_the_body(self):
        self.assertTrue(fused_title_body("Bộ Tư pháp", "Minister of Justice"))
        self.assertTrue(fused_title_body("Bộ Tư pháp", "Justice Minister"))
        self.assertFalse(fused_title_body("Bộ Tư pháp", "Ministry of Justice"))
        self.assertFalse(fused_title_body("Chính phủ", "Prime Minister"))  # the head alone: names no body

    def test_year_must_match_for_documents(self):
        self.assertEqual(verify_pair("Pháp lệnh xử lý vi phạm hành chính năm 2008", VB,
                                     "Ordinance on Handling administrative violations 2002"), ["year_mismatch"])
        self.assertEqual(verify_pair("Pháp lệnh xử lý vi phạm hành chính năm 2008", VB,
                                     "Ordinance on Handling administrative violations"), [])

    def test_document_number_is_a_candidate_even_when_ner_misses_it(self):
        finder = NerSpanFinder(lambda text: [], lambda texts: [(1.0, 0.0)] * len(texts))
        (res,) = finder.find_many([("Nghị định số 99/2013/NĐ-CP", VB, "under 99/2013/ND-CP of the Government")])
        self.assertEqual((res.status, res.en), ("found", "99/2013/ND-CP"))


class LlmAnswerTest(unittest.TestCase):
    def test_parse_requires_a_substring_of_the_translation(self):
        en = "The Ministry of Justice shall guide."
        self.assertEqual(parse_llm_answer('{"en": "Ministry of Justice"}', en), ("Ministry of Justice", "found"))
        self.assertEqual(parse_llm_answer('sure: {"en": "ministry of justice"}', en), ("Ministry of Justice", "found"))
        self.assertEqual(parse_llm_answer('{"en": "Justice Ministry"}', en), (None, "not_in_text"))
        self.assertEqual(parse_llm_answer('{"en": null}', en), (None, "none"))
        self.assertEqual(parse_llm_answer("no json", en), (None, "unparsable"))

    def test_prompt_names_the_entity_and_both_sentences(self):
        prompt = prompt_for_llm("Bộ Tư pháp hướng dẫn.", "Bộ Tư pháp", CQ, "The Ministry of Justice guides.")
        for part in ("Bộ Tư pháp hướng dẫn.", "Entity (government agency", "The Ministry of Justice guides."):
            self.assertIn(part, prompt)


if __name__ == "__main__":
    unittest.main()
