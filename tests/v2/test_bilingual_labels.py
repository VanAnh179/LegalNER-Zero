import importlib.util
from pathlib import Path
import re
import unittest

from legalner_zero.v2.bilingual_labels import (
    ViSpanFinder,
    chunk_text,
    collapsed_offsets,
    en_content_key,
    en_generic_plural,
    known_pairs,
    length_mismatch,
    looks_vietnamese,
    one_name_per_span,
    merge_bead,
    overlaps,
    passage_ranges,
    relink_bead,
    round_trip,
    summarize,
    verify_vi_for_en,
    vi_head_candidates,
)
from legalner_zero.v2.bitext_align import split_units
from legalner_zero.v2.en_span_finder import SpanResult

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_bilingual_labels", ROOT / "scripts/v2/build_bilingual_labels.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

CQ, VB = "CO_QUAN", "VAN_BAN"


class ViCandidatesTest(unittest.TestCase):
    def texts(self, en, vi, label=CQ):
        return {c["text"] for c in vi_head_candidates(en, vi, label)}

    def test_phrases_start_at_the_matching_vi_head(self):
        got = self.texts("Ministry of Justice", "Bộ Tư pháp chủ trì, phối hợp với Bộ Công an.")
        self.assertIn("Bộ Tư pháp", got)
        self.assertIn("Bộ Công an", got)
        self.assertNotIn("Bộ Tư pháp chủ trì", self.texts("Ministry of Justice", "Bộ Tư pháp có trách nhiệm"))
        got = self.texts("Police Department for Administrative Management of Social Order",
                         "gửi Cục Cảnh sát quản lý hành chính về trật tự xã hội để")
        self.assertIn("Cục Cảnh sát quản lý hành chính về trật tự xã hội", got)
        self.assertIn("cơ quan đăng ký hộ tịch", self.texts("civil status registration agency",
                                                            "nộp cho cơ quan đăng ký hộ tịch"))
        self.assertNotIn("BỘ TƯ PHÁP CỘNG", self.texts("MINISTRY OF JUSTICE", "BỘ TƯ PHÁP CỘNG HÒA XÃ HỘI CHỦ NGHĨA"))
        self.assertNotIn("Ủy ban nhân dân cấp huyện ký", self.texts("People's Committee",
                                                                   "Chủ tịch Ủy ban nhân dân cấp huyện ký Giấy"))
        self.assertIn("Nghị định số 126/2021/NĐ-CP",
                      self.texts("Decree No. 126/2021/ND-CP", "theo Nghị định số 126/2021/NĐ-CP ngày 30", VB))

    def test_checks_with_roles_swapped(self):
        self.assertEqual(verify_vi_for_en("Bộ Tư pháp", CQ, "Ministry of Justice"), [])
        self.assertIn("vi_title_leak", verify_vi_for_en("Bộ trưởng Bộ Tư pháp", CQ, "Ministry of Justice"))
        self.assertIn("body_type_mismatch", verify_vi_for_en("Sở Tư pháp", CQ, "Ministry of Justice"))
        self.assertEqual(verify_vi_for_en("Bộ", CQ, "Ministry of Justice"), ["vi_head_only"])
        self.assertEqual(verify_vi_for_en("Chính phủ", CQ, "Government"), [])
        self.assertEqual(verify_vi_for_en("Ủy ban nhân dân", CQ, "People's Committee"), [])

    def test_length_mismatch(self):
        ok = [("Ủy ban nhân dân cấp xã", "People’s Committee of commune, ward, or town"),
              ("Phòng Tư pháp", "Committee Division of Justice"), ("Công an cấp huyện", "police agency of each district"),
              ("Cục Sở hữu trí tuệ", "National Office of Industrial Property"), ("Bộ Công an", "Ministry of Public Security"),
              ("Bộ Nông nghiệp và Môi trường", "Ministry of Agriculture and Environment"),
              ("Bộ Văn hóa, Thể thao và Du lịch", "Ministry of Culture, Sports and Tourism"),
              ("Cục Cảnh sát quản lý hành chính về trật tự xã hội",
               "Police Department for Administrative Management of Social Order"),
              ("Bộ Lao động - Thương binh và Xã hội", "Ministry of Labour, War Invalids and Social Affairs"),
              ("Ủy ban Thường vụ Quốc hội", "National Assembly Standing Committee"),
              ("Bộ Tài chính", "Ministry of Finance"), ("Văn phòng Chính phủ", "Government Office"),
              ("cơ quan đăng ký hộ tịch", "civil status registration agency")]
        for vi, en in ok:
            self.assertEqual(length_mismatch(vi, CQ, en), [], (vi, en))
        self.assertEqual(length_mismatch("Ủy ban nhân dân cấp huyện", CQ,
                                         "People’s Committee of the district signs the marriage certificates"),
                         ["en_longer_than_vi"])
        self.assertEqual(length_mismatch("Ủy ban nhân dân", CQ, "People’s Committee of a commune other than the commune"),
                         ["en_longer_than_vi"])
        self.assertEqual(length_mismatch("Ủy ban nhân dân cấp xã tiến hành niêm yết", CQ, "People's Committee"),
                         ["vi_longer_than_en"])
        self.assertEqual(length_mismatch("cơ quan đăng ký hộ tịch tra cứu thông", CQ, "civil status registration agency"),
                         ["vi_longer_than_en"])
        self.assertEqual(length_mismatch("Luật Hộ tịch", VB, "Law on civil status and submit the original of"),
                         ["en_longer_than_vi"])
        for vi, en in [("Luật Tổ chức Chính phủ ngày 19 tháng 6 năm 2015",
                        "Law on Organization of the Government dated June 19, 2015"),
                       ("NGHỊ ĐỊNH SỐ 22/2023/NĐ-CP", "GOVERNMENT’S DECREE NO. 22/2023/ND-CP"),
                       ("Luật hôn nhân và gia đình Việt Nam", "Law on marriage and family of Vietnam"),
                       ("Pháp lệnh Thi hành án phạt tù", "Ordinance on Execution of Imprisonment Sentences"),
                       ("Luật Tổ chức chính quyền địa phương số 72/2025/QH15",
                        "Law on Local Government Organization No. 72/2025/QH15")]:
            self.assertEqual(length_mismatch(vi, VB, en), [], (vi, en))

    def test_en_content_key_ignores_level_and_plural(self):
        self.assertEqual(en_content_key("provincial People's Committees"), en_content_key("People's Committee"))
        self.assertNotEqual(en_content_key("Ministry of Justice"), en_content_key("Ministry of Finance"))


class ViSpanFinderTest(unittest.TestCase):
    def test_finds_the_vi_phrase_and_rejects_a_closer_rival(self):
        vectors = {"Ministry of Justice": (1.0, 0.0, 0.0), "Bộ Tư pháp": (0.9, 0.1, 0.0),
                   "Ministry of Finance": (0.0, 1.0, 0.0), "Bộ Tài chính": (0.1, 0.9, 0.0)}
        embed = lambda texts: [vectors.get(t, (0.0, 0.0, 1.0)) for t in texts]  # noqa: E731
        finder = ViSpanFinder(lambda text: [], embed)
        (res,) = finder.find_many([("Ministry of Justice", CQ, "Bộ Tư pháp và Bộ Tài chính hướng dẫn")])
        self.assertEqual((res.status, res.en, res.start), ("found", "Bộ Tư pháp", 0))
        # only "Bộ Tài chính" in the VI sentence: closer to the rival "Ministry of Finance"
        vectors.update({"Bộ Tài chính": (0.6, 0.8, 0.0), "Ministry of Finance": (0.5, 0.866, 0.0)})
        (res,) = finder.find_many([("Ministry of Justice", CQ, "Bộ Tài chính hướng dẫn")])
        self.assertEqual(res.status, "found")  # 0.6 similar and a ministry: rules alone accept it
        rival = ViSpanFinder(lambda text: [], embed, contrast=[("Ministry of Finance", CQ)])
        (res,) = rival.find_many([("Ministry of Justice", CQ, "Bộ Tài chính hướng dẫn")])
        self.assertEqual((res.status, res.reasons), ("rejected", ["closer_to_other_entity"]))


class RoundTripTest(unittest.TestCase):
    class Reverse:
        def __init__(self, result):
            self.result, self.calls = result, []

        def find_many(self, items):
            self.calls.append(list(items))
            return [self.result for _ in items]

    def test_contrast_rejection_is_lifted_only_when_the_reverse_lands_on_the_entity(self):
        vi_text = "Bộ Công an hướng dẫn"
        query = [("Bộ Công an", CQ, "the Ministry of Public Security guides", vi_text, 0, 10)]
        rejected = lambda: [SpanResult("rejected", "Ministry of Public Security", 4, 31, 0.76,  # noqa: E731
                                       ["closer_to_other_entity"])]
        results = rejected()
        rev = self.Reverse(SpanResult("found", "Bộ Công an", 0, 10, 0.8))
        self.assertEqual(round_trip(query, results, rev), {0: "passed"})
        self.assertEqual((results[0].status, results[0].reasons), ("found", []))
        self.assertEqual(rev.calls, [[("Ministry of Public Security", CQ, vi_text)]])
        # the reverse lands elsewhere: stays rejected
        results = rejected()
        self.assertEqual(round_trip(query, results, self.Reverse(SpanResult("found", "hướng dẫn", 11, 20))), {})
        self.assertEqual(results[0].status, "rejected")
        # both directions pick each other and both fail only the contrast check: "mutual", only where allowed
        both = SpanResult("rejected", "Bộ Công an", 0, 10, 0.7, ["closer_to_other_entity"])
        self.assertEqual(round_trip(query, rejected(), self.Reverse(both)), {})
        self.assertEqual(round_trip(query, rejected(), self.Reverse(both), mutual_anchors=[[]]), {})
        # the forward phrase must be an entity the other side's NER found, not a cut ("Law on civil")
        self.assertEqual(round_trip(query, rejected(), self.Reverse(both), mutual_anchors=[[(4, 22)]]), {})
        self.assertEqual(round_trip(query, rejected(), self.Reverse(both), mutual_anchors=[[(4, 31)]]), {0: "mutual"})
        # other reasons: no second chance, no reverse call
        results = [SpanResult("rejected", "Minister", 4, 12, 0.7, ["title_leak"])]
        rev = self.Reverse(SpanResult("found", "Bộ Công an", 0, 10))
        self.assertEqual(round_trip(query, results, rev), {})
        self.assertEqual(rev.calls, [])

    def test_vietnamese_in_the_english_column(self):
        self.assertTrue(looks_vietnamese("BỘ THÔNG TIN VÀ TRUYỀN THÔNG ban hành Thông tư"))
        self.assertFalse(looks_vietnamese("The Ministry of Information and Communications (Bộ TT&TT) issues"))
        self.assertFalse(looks_vietnamese("Decree No. 48/2022/ND-CP"))


class BeadRulesTest(unittest.TestCase):
    def test_one_name_per_span(self):
        from legalner_zero.v2.en_span_finder import content_key

        names = ["Luật Căn cước", "Luật Hộ tịch", "Luật Căn cước"]
        results = [SpanResult("found", "Law on Identification", 70, 91, 0.80),
                   SpanResult("found", "Law on Identification", 70, 91, 0.69),
                   SpanResult("found", "Law on Identification", 70, 91, 0.78)]
        self.assertEqual(one_name_per_span(names, results, content_key), 1)
        self.assertEqual([r.status for r in results], ["found", "rejected", "found"])  # the same law twice may share
        self.assertEqual(results[1].reasons, ["span_taken"])

    def test_generic_plural_and_inner_body(self):
        from legalner_zero.v2.en_span_finder import verify_pair

        self.assertEqual(en_generic_plural("Chính phủ", CQ, "governments"), ["en_generic_plural"])
        self.assertEqual(en_generic_plural("Chính phủ", CQ, "Government"), [])
        self.assertEqual(en_generic_plural("Văn phòng công chứng", CQ, "notary offices"), [])  # says which kind
        self.assertEqual(en_generic_plural("Chính phủ", CQ, "local governments"), ["en_generic_plural"])
        self.assertIn("inner_body_mismatch", verify_pair("cơ quan Công an cấp tỉnh", CQ, "provincial tax office"))
        self.assertEqual(verify_pair("Văn phòng Chính phủ", CQ, "Government Office"), [])
        self.assertEqual(verify_pair("Cục Thuế", CQ, "Tax Department"), [])

    def test_vi_head_inside_a_compound_is_no_head(self):
        got = {c["text"] for c in vi_head_candidates("Department of Justice", "Văn phòng công chứng có nghĩa vụ", CQ)}
        self.assertNotIn("phòng công chứng", got)


class MergeBeadTest(unittest.TestCase):
    def test_both_directions_one_side_and_recovered_entities(self):
        vi_ents = [{"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": CQ, "score": 0.9},
                   {"start": 14, "end": 24, "text": "Bộ Công an", "label": CQ, "score": 0.8}]
        en_ents = [{"start": 4, "end": 23, "text": "Ministry of Justice", "label": CQ, "score": 0.9}]
        vi2en = [SpanResult("found", "Ministry of Justice", 4, 23), SpanResult("found", "Ministry of Public Security", 28, 55)]
        en2vi = [SpanResult("found", "Bộ Tư pháp", 0, 10)]
        out = merge_bead(vi_ents, en_ents, vi2en, en2vi)
        self.assertEqual([(p["vi"], p["en"], p["status"]) for p in out["pairs"]], [(0, 0, "both"), (1, 1, "vi2en")])
        self.assertEqual(out["en"][1]["source"], "from_vi")  # EN NER missed it; the VI side found it
        self.assertEqual([e["status"] for e in out["vi"]], ["both", "vi2en"])
        self.assertEqual(out["vi"][0]["match"]["en"], "Ministry of Justice")
        self.assertNotIn("phrases", out["pairs"][0])
        out = merge_bead(vi_ents[:1], [{"start": 0, "end": 27, "text": "Ministry of Justice or Bank",
                                        "label": CQ, "score": 0.9}], [SpanResult("found", "Ministry of Justice", 0, 19)],
                         [SpanResult("rejected")])
        self.assertEqual(out["pairs"][0]["phrases"]["vi2en"]["text"], "Ministry of Justice")

    def test_a_phrase_that_only_touches_an_entity_is_a_new_entity(self):
        vi_ents = [{"start": 30, "end": 46, "text": "Công an cấp tỉnh", "label": CQ, "score": 0.9}]
        en_ents = [{"start": 0, "end": 21, "text": "provincial tax office", "label": CQ, "score": 0.9}]
        out = merge_bead(vi_ents, en_ents, [SpanResult("rejected")],
                         [SpanResult("found", "cơ quan thuế cấp tỉnh", 15, 36)])
        self.assertEqual(len(out["vi"]), 2)
        self.assertEqual((out["vi"][0]["status"], out["vi"][1]["source"]), ("unmatched", "from_en"))

    def test_unmatched_keeps_its_reasons(self):
        out = merge_bead([{"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": CQ, "score": 0.9}], [],
                         [SpanResult("rejected", "Minister of Justice", 0, 19, 0.8, ["title_leak"])], [])
        self.assertEqual((out["vi"][0]["status"], out["vi"][0]["reasons"]), ("unmatched", ["title_leak"]))


class HelpersTest(unittest.TestCase):
    def test_passages_and_chunks(self):
        doc = "Điều 1. Giữ.\n\nĐiều 2. Đoạn lệch cần loại.\n\nĐiều 3. Giữ."
        ranges = passage_ranges(doc, ["Điều 2. Đoạn lệch cần loại.", "không có"])
        self.assertEqual(len(ranges), 1)
        self.assertTrue(overlaps(doc.find("Đoạn"), doc.find("Đoạn") + 4, ranges))
        self.assertFalse(overlaps(0, 5, ranges))
        # the review file joins lines the markdown breaks and drops indentation and bold marks
        md = "Điều 1. Giữ.\n\n3. Người nhân danh\n  3.1. Chỉ **những** người\nquy định.\n\nĐiều 4. Giữ."
        (r,) = passage_ranges(md, ["3. Người nhân danh 3.1. Chỉ những người quy định."])
        self.assertEqual(md[r[0]:r[1]], "3. Người nhân danh\n  3.1. Chỉ **những** người\nquy định.")
        long_doc = "Mở đầu. " + " ".join(f"câu{i}" for i in range(200)) + " Hết."
        passage = " ".join(f"câu{i}" for i in range(200)).replace("câu100", "CÂU-SỬA")
        (r,) = passage_ranges(long_doc, [passage], probe=50)
        self.assertEqual(long_doc[r[0]:r[1]], " ".join(f"câu{i}" for i in range(200)))
        text = " ".join(f"w{i}" for i in range(650))
        pieces = chunk_text(text, max_words=300)
        self.assertEqual(len(pieces), 3)
        self.assertEqual(text[pieces[1][0]:].split()[0], "w300")

    def test_collapsed_offsets_map_back_to_the_document(self):
        doc = "  Điều 1.\n\nBộ   Tư\npháp\u00a0và  Sở Tư pháp.  \n"
        start, end = 2, len(doc.rstrip())
        collapsed = re.sub(r"\s+", " ", doc[start:end]).strip()
        cmap = collapsed_offsets(doc, start, end)
        self.assertEqual(len(cmap), len(collapsed) + 1)
        for k, ch in enumerate(collapsed):
            self.assertTrue(doc[cmap[k]] == ch or (ch == " " and doc[cmap[k]].isspace()), (k, ch))
        k = collapsed.find("Bộ Tư pháp")
        self.assertEqual(doc[cmap[k]: cmap[k + len("Bộ Tư pháp") - 1] + 1], "Bộ   Tư\npháp")


class BeadLayoutTest(unittest.TestCase):
    def test_bead_text_spans_and_document_offsets(self):
        doc = "Điều 1. Bộ  Tư pháp\nchủ trì. Sở Tư   pháp phối hợp.\n\nĐiều 2. Khác."
        units = split_units(doc)
        idxs = tuple(range(len(units) - 1))
        lay = runner.BeadLayout(doc, units, idxs)
        self.assertEqual(lay.text, " ".join(units[k].text for k in idxs))
        spans = {u.text: [] for u in units}
        for k in idxs:
            for name in ("Bộ Tư pháp", "Sở Tư pháp"):
                pos = units[k].text.find(name)
                if pos >= 0:
                    spans[units[k].text].append({"start": pos, "end": pos + len(name), "text": name,
                                                 "label": CQ, "score": 0.9})
        got = lay.spans(spans)
        self.assertEqual([lay.text[s["start"]:s["end"]] for s in got], ["Bộ Tư pháp", "Sở Tư pháp"])
        docs = [doc[slice(*lay.doc_span(s["start"], s["end"]))] for s in got]
        self.assertEqual(docs, ["Bộ  Tư pháp", "Sở Tư   pháp"])


class LongerSpanTest(unittest.TestCase):
    def test_whole_name_beats_a_cut_one_but_not_a_date_clause(self):
        from legalner_zero.v2.en_span_finder import NerSpanFinder, prefer_longer, snap_to_ner, trim_possessive

        self.assertEqual(trim_possessive({"start": 3, "end": 15, "text": "Government’s"})["text"], "Government")
        trimmed = trim_possessive({"start": 0, "end": 34, "text": "Each provincial People's Committee"})
        self.assertEqual((trimmed["start"], trimmed["text"]), (5, "provincial People's Committee"))
        for raw, want in [("The private notary office", "private notary office"), ("notary offices.", "notary offices"),
                          ("(the Government’s)", "Government"), ("People's Committee", "People's Committee")]:
            got = trim_possessive({"start": 10, "end": 10 + len(raw), "text": raw})
            self.assertEqual(got["text"], want)
            self.assertEqual(raw[got["start"] - 10 : got["end"] - 10], want)
        short = {"start": 7, "end": 24, "text": "Law on topography"}
        whole = {"start": 7, "end": 40, "text": "Law on topography and cartography"}
        dated = {"start": 7, "end": 52, "text": "Law on topography and cartography dated 2018"}
        scored = [(0.85, short, None), (0.84, whole, None), (0.84, dated, None)]
        ok = lambda s_, c_, v_: []  # noqa: E731
        code = {"start": 0, "end": 14, "text": "136/2021/NĐ-CP", "score": 1.0, "kind": "code"}
        head = {"start": 0, "end": 30, "text": "NGHỊ ĐỊNH SỐ 136/2021/NĐ-CP", "score": 0.0}
        self.assertIs(snap_to_ner((0.8, head, None), [(0.8, head, None), (0.79, code, None)], ok, 0.5)[1], head)
        self.assertIs(prefer_longer(scored[0], scored, ok)[1], whole)
        self.assertIs(prefer_longer(scored[0], scored[:1] + [(0.80, whole, None)], ok)[1], short)
        self.assertIs(prefer_longer(scored[0], scored, lambda s_, c_, v_: ["x"] if c_ is whole else [])[1], short)
        verb = {"start": 7, "end": 41, "text": "Law on topography to be amended by"}
        self.assertIs(prefer_longer(scored[0], [scored[0], (0.85, verb, None)], ok)[1], short)
        vi_short = {"start": 0, "end": 23, "text": "cơ quan đăng ký hộ tịch"}
        vi_verb = {"start": 0, "end": 37, "text": "cơ quan đăng ký hộ tịch tra cứu thông"}
        self.assertIs(prefer_longer((0.8, vi_short, None), [(0.8, vi_short, None), (0.79, vi_verb, None)], ok)[1],
                      vi_short)
        from legalner_zero.v2.en_span_finder import snap_to_ner

        cut = {"start": 4, "end": 33, "text": "Office of Industrial Property", "score": 0.0}
        ner = {"start": 0, "end": 33, "text": "National Office of Industrial Property", "score": 0.4}
        far = {"start": 40, "end": 60, "text": "Ministry of Science", "score": 0.9}
        scored = [(0.7, cut, None), (0.65, ner, None), (0.6, far, None)]
        self.assertIs(snap_to_ner(scored[0], scored, ok, 0.5)[1], ner)
        self.assertIs(snap_to_ner(scored[0], scored, ok, 0.66)[1], cut)  # NER span not similar enough
        self.assertIs(snap_to_ner(scored[0], scored, lambda s_, c_, v_: ["x"] if c_ is ner else [], 0.5)[1], cut)
        self.assertIs(snap_to_ner((0.65, ner, None), scored, ok, 0.5)[1], ner)  # already NER's
        en_text = "detailing the Law on Topography and Cartography, as amended"
        vecs = {"Luật Đo đạc và bản đồ": (1.0, 0.0), "Law on Topography": (0.9, 0.436),
                "Law on Topography and Cartography": (0.885, 0.466)}
        finder = NerSpanFinder(lambda t: [], lambda texts: [vecs.get(t, (0.0, 1.0)) for t in texts])
        (res,) = finder.find_many([("Luật Đo đạc và bản đồ", VB, en_text)])
        self.assertEqual((res.status, res.en), ("found", "Law on Topography and Cartography"))

    def _bead(self, vi_text, en_text, vi_names, en_names, links):
        """A merged bead: entities at each occurrence of the given names, `links` as (vi index, en index, status)."""
        def ents(text, names):
            out, pos = [], {}
            for name, label in names:
                k = text.index(name, pos.get(name, 0))
                pos[name] = k + 1
                out.append({"start": k, "end": k + len(name), "text": name, "label": label, "source": "ner"})
            return out
        vi, en = ents(vi_text, vi_names), ents(en_text, en_names)
        pairs = [{"vi": i, "en": j, "directions": [s] if s != "both" else ["en2vi", "vi2en"], "status": s}
                 for i, j, s in links]
        for side, key in ((vi, "vi"), (en, "en")):
            for idx, e in enumerate(side):
                mine = [p for p in pairs if p[key] == idx]
                e["links"] = [p["en" if key == "vi" else "vi"] for p in mine]
                e["status"] = mine[0]["status"] if mine else "unmatched"
        return {"split": "train", "sample_id": "x/1", "bead": 0, "excluded": False, "vi_text": vi_text,
                "en_text": en_text, "vi_entities": vi, "en_entities": en, "pairs": pairs}

    def test_relink_pairs_repeated_names_by_position(self):
        # Trach_nhiem_hinh_su/94#29: the second VI copy took the first EN copy, the first VI copy was left unmatched
        rec = self._bead("Khi xem xét, Bộ Công an thấy chưa đủ điều kiện theo Luật X thì Bộ Công an thông báo.",
                         "When reviewing, the Ministry of Public Security sees it is not eligible under Law X, "
                         "the Ministry of Public Security shall notify.",
                         [("Bộ Công an", CQ), ("Bộ Công an", CQ)],
                         [("Ministry of Public Security", CQ), ("Ministry of Public Security", CQ)],
                         [(1, 0, "both"), (1, 1, "en2vi")])
        self.assertEqual(relink_bead(rec), 2)  # (1, 0) dropped, (0, 0) added
        self.assertEqual(sorted((p["vi"], p["en"], p["status"]) for p in rec["pairs"]),
                         [(0, 0, "relinked"), (1, 1, "en2vi")])
        self.assertEqual([e["status"] for e in rec["vi_entities"]], ["relinked", "en2vi"])
        self.assertEqual(rec["pairs"][0]["en_text"], "Ministry of Public Security")

    def test_relink_leaves_an_extra_copy_unmatched(self):
        # Quyen_dan_su/162#13: "Bộ trưởng Bộ Tư pháp" is "Minister of Justice", so VI has one copy more than EN
        rec = self._bead("Bộ trưởng Bộ Tư pháp ban hành Thông tư của Bộ Tư pháp hướng dẫn và Thông tư của Bộ Tư pháp.",
                         "The Minister of Justice promulgates the Circular by the Ministry of Justice guiding "
                         "and the Circular by the Ministry of Justice.",
                         [("Bộ Tư pháp", CQ)] * 3, [("Ministry of Justice", CQ)] * 2,
                         [(0, 0, "both"), (0, 1, "en2vi")])
        relink_bead(rec)
        self.assertEqual(sorted((p["vi"], p["en"]) for p in rec["pairs"]), [(1, 0), (2, 1)])
        self.assertEqual(rec["vi_entities"][0]["status"], "unmatched")

    def test_relink_known_pair_needs_both_names_labeled(self):
        rec = self._bead("Đề nghị Kho bạc Nhà nước hoàn trả.", "Requesting the State Treasury to refund.",
                         [("Kho bạc Nhà nước", CQ)], [("State Treasury", CQ)], [])
        known = known_pairs([{"vi": "Kho bạc Nhà nước", "en": "State Treasury", "label": CQ, "count": 9, "docs": 4,
                              "status": {"both": 3, "vi2en": 6}},
                             {"vi": "Bộ Tài chính", "en": "Ministry of Finance", "label": CQ, "count": 9, "docs": 2,
                              "status": {"both": 9}}])
        self.assertEqual(known, {("kho bạc nhà nước", CQ): {"state treasury"}})  # 2 docs: not enough
        sibling = known_pairs([{"vi": "Bộ Công an", "en": "Ministry of Public Security", "label": CQ, "count": 900,
                                "docs": 300, "status": {"both": 500}},
                               {"vi": "Bộ Quốc phòng", "en": "Ministry of Public Security", "label": CQ, "count": 25,
                                "docs": 12, "status": {"both": 3, "vi2en": 22}}])
        self.assertEqual(sibling, {("bộ công an", CQ): {"ministry of public security"}})
        self.assertEqual(relink_bead(rec, known), 1)
        self.assertEqual(rec["pairs"][0]["status"], "known_pair")
        lone = self._bead("Đề nghị Kho bạc Nhà nước hoàn trả.", "Requesting the Slate Treasury to refund.",
                          [("Kho bạc Nhà nước", CQ)], [], [])
        self.assertEqual(relink_bead(lone, known), 0)

    def test_relink_drops_a_phrase_entity_left_without_link(self):
        rec = self._bead("Bộ Tư pháp và Bộ Tư pháp.", "Ministry of Justice and the Ministry of Justice.",
                         [("Bộ Tư pháp", CQ)] * 2, [("Ministry of Justice", CQ)] * 2, [(0, 0, "both"), (1, 0, "vi2en")])
        rec["en_entities"][1]["source"] = "from_vi"  # only there because a direction found it
        rec["pairs"].append({"vi": 1, "en": 1, "directions": ["vi2en"], "status": "vi2en"})
        rec["pairs"] = [p for p in rec["pairs"] if (p["vi"], p["en"]) != (1, 0)]
        self.assertEqual(relink_bead(rec), 0)  # already one-to-one: nothing to change
        self.assertEqual(len(rec["en_entities"]), 2)

    def test_relink_keeps_a_single_pair_whatever_the_word_order(self):
        rec = self._bead("Theo Nghị định này của Chính phủ.", "The Government's Decree says so.",
                         [("Chính phủ", CQ)], [("Government", CQ)], [(0, 0, "vi2en")])
        self.assertEqual(relink_bead(rec), 0)
        self.assertEqual(rec["pairs"][0]["status"], "vi2en")

    def test_relink_projects_a_copy_the_ner_missed(self):
        # three VI copies, EN has three too but NER labeled one; "Government Office" is another body
        rec = self._bead("Chính phủ giao, Chính phủ quyết định và Chính phủ ban hành.",
                         "The Government assigns, the Government decides, the Government Office and the "
                         "Government issues.",
                         [("Chính phủ", CQ)] * 3, [("Government", CQ)], [(0, 0, "both"), (1, 0, "vi2en"),
                                                                        (2, 0, "vi2en")])
        relink_bead(rec, doc_span=lambda side, a, b: (a + 100, b + 100))
        made = [e for e in rec["en_entities"] if e.get("repeat")]
        self.assertEqual([(e["start"], e["doc_start"]) for e in made], [(28, 128), (78, 178)])
        self.assertEqual(sorted((p["vi"], p["en"], p["status"]) for p in rec["pairs"]),
                         [(0, 0, "both"), (1, 1, "relinked"), (2, 2, "relinked")])

    def test_relink_ignores_the_first_occurrence_both_link(self):
        # Thu_tuc_to_tung/15#84: "Văn phòng Bộ NN&MT" is "The Ministry Office"; the first EN copy is the second VI one
        rec = self._bead("Văn phòng Bộ Nông nghiệp và Môi trường đăng danh sách thuộc Bộ Nông nghiệp và Môi trường "
                         "trên Cổng của Bộ Nông nghiệp và Môi trường; cấp thẻ cho cá nhân thuộc Bộ Nông nghiệp và Môi trường.",
                         "The Ministry Office publishes the list under the Ministry of Agriculture and Environment on "
                         "the Ministry's portal; issues cards to individuals under the Ministry of Agriculture and "
                         "Environment.",
                         [("Bộ Nông nghiệp và Môi trường", CQ)] * 4, [("Ministry of Agriculture and Environment", CQ)] * 2,
                         [(0, 0, "both"), (0, 1, "en2vi")])
        relink_bead(rec)
        self.assertEqual([(p["vi"], p["en"]) for p in rec["pairs"]], [(1, 0), (3, 1)])

    def test_relink_leaves_out_the_copy_inside_a_title(self):
        # Bat_dong_san/6#290: "Thủ tướng Chính phủ" is "Prime Minister"; the other "Chính phủ" is the Government
        rec = self._bead("Theo quyết định của Thủ tướng Chính phủ; theo quy định của Chính phủ, Thủ tướng.",
                         "According to the Prime Minister's decisions; according to regulations of the Government.",
                         [("Chính phủ", CQ)] * 2, [("Government", CQ)], [(0, 0, "vi2en"), (1, 0, "vi2en")])
        relink_bead(rec)
        self.assertEqual([(p["vi"], p["en"]) for p in rec["pairs"]], [(1, 0)])

    def test_summarize_counts_pairs_and_entities(self):
        rec = self._bead("Bộ Công an và Bộ Công an.", "Ministry of Public Security and Ministry of Public Security.",
                         [("Bộ Công an", CQ)] * 2, [("Ministry of Public Security", CQ)] * 2,
                         [(0, 0, "both"), (0, 1, "en2vi")])
        relink_bead(rec)
        unique, status, entities = summarize([rec])
        self.assertEqual(unique[0]["count"], 2)
        self.assertEqual(unique[0]["status"], {"both": 1, "relinked": 1})
        self.assertEqual(status[("train", CQ, "relinked")], 1)
        self.assertEqual(entities[("train", "vi", CQ, "ner", "relinked")], 1)

    def test_eamt_records_keep_trusted_pairs_only(self):
        from legalner_zero.v2.bilingual_labels import eamt_records
        from legalner_zero.v2.eamt_eval import m_eta, prepare_records

        rec = self._bead("Bộ Tư pháp và Luật Đất đai.", "Ministry of Justice and the Land Law.",
                         [("Bộ Tư pháp", CQ), ("Luật Đất đai", VB)], [("Ministry of Justice", CQ), ("Land Law", VB)],
                         [(0, 0, "vi2en"), (1, 1, "en2vi")])
        for p in rec["pairs"]:
            p["en_text"] = rec["en_entities"][p["en"]]["text"]
        rec.update(split="public_test", bead=3)
        skipped = {**rec, "bead": 4, "excluded": True}
        untranslated = {**rec, "bead": 5, "en_untranslated": True}
        train = {**rec, "split": "train"}
        out, counts = eamt_records([untranslated, train, skipped, rec])
        self.assertEqual([r["segment_id"] for r in out], ["x/1#3"])
        self.assertEqual([(e["text"], e["en_refs"]) for e in out[0]["entities"]],
                         [("Bộ Tư pháp", ["Ministry of Justice"]), ("Luật Đất đai", [])])  # en2vi-only left out
        self.assertEqual((counts["beads_skipped"], counts["pairs_dropped:en2vi"], counts["entities_with_refs"]),
                         (2, 1, 1))
        # eval_eamt reads it as it is; the human reference as output finds every reference
        records = prepare_records(out, {"x/1#3": out[0]["ref"]})
        self.assertEqual((m_eta(records)["score"], m_eta(records)["coverage"]), (1.0, 0.5))
        self.assertEqual(eamt_records([rec], statuses=("vi2en", "en2vi"))[1]["entities_with_refs"], 2)


if __name__ == "__main__":
    unittest.main()
