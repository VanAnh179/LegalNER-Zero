import importlib.util
import random
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sample_public_test_segments.py"
spec = importlib.util.spec_from_file_location("sample_public_test_segments", SCRIPT)
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)


WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
         "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango"]


def seg(doc, n, text, section="s", kind="list", domain="Bat_dong_san"):
    return {
        "sample_id": doc, "domain": domain, "segment_id": f"{doc}:SEG_{n:06d}", "section_id": f"{doc}:{section}",
        "kind": kind, "text": text, "van_ban_cue": False, "co_quan_cue": False, "trap_phrase": False,
    }


class AllocateTest(unittest.TestCase):
    def test_sums_to_total_and_respects_floor(self):
        sizes = {"a": 67, "b": 25, "c": 20, "d": 15, "e": 66}
        quota = sampler.allocate(sizes, 60, 8)
        self.assertEqual(sum(quota.values()), 60)
        self.assertTrue(all(q >= 8 for q in quota.values()))
        self.assertEqual(quota["d"], 8)
        self.assertGreaterEqual(quota["a"], quota["b"])

    def test_proportional_when_no_document_is_small(self):
        quota = sampler.allocate({"a": 300, "b": 100}, 40, 2)
        self.assertEqual(quota, {"a": 30, "b": 10})

    def test_rejects_quota_above_document_size(self):
        with self.assertRaises(ValueError):
            sampler.allocate({"a": 5, "b": 100}, 60, 8)


class SimilarTest(unittest.TestCase):
    def test_exact_after_normalization(self):
        self.assertEqual(sampler.normalize("  Căn  cứ\nLuật X "), "căn cứ luật x")

    def test_near_duplicate_threshold(self):
        a = sampler.normalize("Căn cứ Luật Tổ chức Chính phủ ngày 19 tháng 6 năm 2015;")
        b = sampler.normalize("Căn cứ Luật Tổ chức Chính phủ ngày 18 tháng 02 năm 2025;")
        c = sampler.normalize("Tên Tòa án ra quyết định và ngày, tháng, năm ban hành;")
        self.assertTrue(sampler.similar(a, a))
        self.assertTrue(sampler.similar(a, b))
        self.assertFalse(sampler.similar(a, c))

    def test_first_match_agrees_with_similar(self):
        texts = ["căn cứ luật a ngày 1", "căn cứ luật a ngày 2", "hoàn toàn khác biệt về nội dung"]
        refs = ["hoàn toàn khác biệt về nội dung", "căn cứ luật a ngày 1"]
        self.assertEqual(sampler.first_match(texts, refs), [1, 1, 0])
        self.assertEqual(sampler.first_match(["không liên quan"], refs), [None])


class DrawDocumentTest(unittest.TestCase):
    def test_skips_near_duplicates_and_spreads_sections(self):
        rows = [seg("d/1", i, f"{WORDS[i]} " * 6, section=f"s{i % 3}") for i in range(12)]
        rows.append(seg("d/1", 99, rows[0]["text"], section="s0"))  # exact copy of rows[0]
        kept: list[str] = []
        got = sampler.draw_document(rows, 6, random.Random("t"), kept)
        texts = [sampler.normalize(r["text"]) for r in got]
        self.assertEqual(len(set(texts)), 6)
        self.assertEqual(len(kept), 6)
        self.assertEqual({r["section_id"] for r in got[:3]}, {"d/1:s0", "d/1:s1", "d/1:s2"})

    def test_same_seed_same_draw(self):
        rows = [seg("d/1", i, f"{WORDS[i]} " * 6) for i in range(20)]
        one = sampler.draw_document(rows, 5, random.Random("k"), [])
        two = sampler.draw_document(list(reversed(rows)), 5, random.Random("k"), [])
        self.assertEqual([r["segment_id"] for r in one], [r["segment_id"] for r in two])

    def test_raises_when_not_enough_distinct_segments(self):
        rows = [seg("d/1", i, "giống hệt nhau hoàn toàn") for i in range(5)]
        with self.assertRaises(RuntimeError):
            sampler.draw_document(rows, 2, random.Random("t"), [])


class ChooseDoubleTest(unittest.TestCase):
    def make_sample(self):
        rows = []
        for domain, docs in (("Bat_dong_san", ("b/1", "b/2")), ("Thu_tuc_to_tung", ("t/1", "t/2"))):
            for doc in docs:
                for i in range(30):
                    r = seg(doc, i, f"{WORDS[i % 20]}{i} {doc} " * 4, domain=domain, kind="signature" if i % 3 == 0 else "list")
                    r["co_quan_cue"] = i % 4 == 0
                    rows.append(r)
        return rows

    def test_quota_per_domain_and_exclusions(self):
        sample = self.make_sample()
        # only the documents in `sample` matter; shrink to the fixed per-domain totals
        sampler.DOUBLE_TOTAL, original = 6, sampler.DOUBLE_TOTAL
        try:
            chosen = sampler.choose_double(sample, 7)
        finally:
            sampler.DOUBLE_TOTAL = original
        by_id = {r["segment_id"]: r for r in sample}
        self.assertEqual(len(chosen), 12)
        for domain in ("Bat_dong_san", "Thu_tuc_to_tung"):
            picked = [by_id[i] for i in chosen if by_id[i]["domain"] == domain]
            self.assertEqual(len(picked), 6)
            self.assertTrue(all(r["kind"] != "signature" for r in picked))
            self.assertGreaterEqual(sum(sampler.has_cue(r) for r in picked), 2)


class CuesTest(unittest.TestCase):
    def test_lowercase_letters_do_not_count_as_capitals(self):
        self.assertEqual(sampler.cues("Tòa án đã có hiệu lực")["stratum"], "plain_negative")
        self.assertEqual(sampler.cues("Hội đồng để xem xét")["stratum"], "plain_negative")

    def test_named_agency_and_law_are_cues(self):
        self.assertTrue(sampler.cues("Báo cáo Bộ Xây dựng")["co_quan_cue"])
        self.assertTrue(sampler.cues("Tòa án nhân dân tối cao")["co_quan_cue"])
        self.assertTrue(sampler.cues("theo Luật Đất đai ngày 3 tháng 1")["van_ban_cue"])


class ValidateTest(unittest.TestCase):
    def run_validate(self, signature_in_double: bool):
        pool = [seg("d/1", i, f"{WORDS[i]} " * 6) for i in range(4)]
        if signature_in_double:
            pool[0]["kind"] = "signature"
        double = {pool[0]["segment_id"], pool[1]["segment_id"]}
        saved = (sampler.DOMAIN_TOTAL, sampler.DOUBLE_TOTAL, sampler.DOMAIN_DOCS, sampler.DOUBLE_DOC_FLOOR)
        sampler.DOMAIN_TOTAL, sampler.DOUBLE_TOTAL, sampler.DOMAIN_DOCS, sampler.DOUBLE_DOC_FLOOR = 4, 2, {"Bat_dong_san": 1}, 2
        try:
            sampler.validate([dict(r) for r in pool], double, pool, [], {"d/1": 4})
        finally:
            sampler.DOMAIN_TOTAL, sampler.DOUBLE_TOTAL, sampler.DOMAIN_DOCS, sampler.DOUBLE_DOC_FLOOR = saved

    def test_valid_sample_passes(self):
        self.run_validate(signature_in_double=False)

    def test_rejects_double_annotation_of_signature(self):
        with self.assertRaisesRegex(AssertionError, "not suitable for double annotation"):
            self.run_validate(signature_in_double=True)


class LockTest(unittest.TestCase):
    def test_refuses_to_replace_different_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            sampler.write_locked(path, "a\n", overwrite=False)
            sampler.write_locked(path, "a\n", overwrite=False)  # identical content is fine
            with self.assertRaises(SystemExit):
                sampler.write_locked(path, "b\n", overwrite=False)
            self.assertEqual(path.read_text(encoding="utf-8"), "a\n")
            sampler.write_locked(path, "b\n", overwrite=True)
            self.assertEqual(path.read_text(encoding="utf-8"), "b\n")


if __name__ == "__main__":
    unittest.main()
