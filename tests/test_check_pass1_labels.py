import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_pass1_labels.py"
spec = importlib.util.spec_from_file_location("check_pass1_labels", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

SAMPLE = [
    {"segment_id": "A/1:SEG_1", "domain": "A", "text": "Căn cứ Nghị định số 1/2020/NĐ-CP của Chính phủ;"},
    {"segment_id": "B/2:SEG_1", "domain": "B", "text": "Không có gì."},
]


def row(segment_id, entities, status="done", flagged=False, note=""):
    return {"segment_id": segment_id, "entities": entities, "status": status, "needs_decision": flagged, "note": note}


def span(start, end, text, label="VAN_BAN"):
    return {"start": start, "end": end, "text": text, "label": label}


GOOD = [
    row("A/1:SEG_1", [span(7, 32, "Nghị định số 1/2020/NĐ-CP"), span(37, 46, "Chính phủ", "CO_QUAN")]),
    row("B/2:SEG_1", []),
]


class CheckLabelsTest(unittest.TestCase):
    def errors(self, rows, per_domain=1):
        return checker.check_labels(rows, SAMPLE, per_domain)

    def test_valid_file_passes(self):
        self.assertEqual(self.errors(GOOD), [])

    def test_missing_and_duplicate_ids_fail(self):
        self.assertTrue(self.errors(GOOD[:1]))
        self.assertTrue(self.errors(GOOD + [GOOD[0]]))

    def test_order_must_follow_sample(self):
        self.assertTrue(self.errors(GOOD[::-1]))

    def test_domain_quota_is_checked(self):
        self.assertTrue(self.errors(GOOD, per_domain=60))

    def test_text_mismatch_fails(self):
        bad = [row("A/1:SEG_1", [span(7, 31, "Nghị định số 1/2020/NĐ-CP")]), GOOD[1]]
        self.assertTrue(any("differs" in e for e in self.errors(bad)))

    def test_range_outside_text_fails(self):
        bad = [row("A/1:SEG_1", [span(7, 999, "x")]), GOOD[1]]
        self.assertTrue(any("invalid range" in e for e in self.errors(bad)))

    def test_unknown_label_fails(self):
        bad = [row("A/1:SEG_1", [span(37, 46, "Chính phủ", "TO_CHUC")]), GOOD[1]]
        self.assertTrue(any("unknown label" in e for e in self.errors(bad)))

    def test_overlap_fails(self):
        bad = [row("A/1:SEG_1", [span(7, 32, "Nghị định số 1/2020/NĐ-CP"), span(14, 32, "h số 1/2020/NĐ-CP")]), GOOD[1]]
        self.assertTrue(any("overlaps" in e for e in self.errors(bad)))

    def test_edge_character_fails(self):
        bad = [row("A/1:SEG_1", [span(37, 47, "Chính phủ;", "CO_QUAN")]), GOOD[1]]
        self.assertTrue(any("edge character" in e for e in self.errors(bad)))

    def test_flag_rules(self):
        no_note = [GOOD[0], row("B/2:SEG_1", [], flagged=True)]
        self.assertTrue(any("requires a note" in e for e in self.errors(no_note)))
        pending = [GOOD[0], row("B/2:SEG_1", [], status="pending_decision", note="x")]
        self.assertTrue(any("pending_decision requires needs_decision" in e for e in self.errors(pending)))
        ok = [GOOD[0], row("B/2:SEG_1", [], status="pending_decision", flagged=True, note="x")]
        self.assertEqual(self.errors(ok), [])
        done_flagged = [GOOD[0], row("B/2:SEG_1", [], flagged=True, note="x")]
        self.assertTrue(any("requires status pending_decision" in e for e in self.errors(done_flagged)))

    def test_unknown_status_fails(self):
        bad = [GOOD[0], row("B/2:SEG_1", [], status="maybe")]
        self.assertTrue(any("unknown status" in e for e in self.errors(bad)))


class SplitFilesTest(unittest.TestCase):
    """`--double` keeps the double-annotation segments out of the main label file."""

    def run_main(self, main_rows, double_rows, per_domain="1", sample=None):
        sample = sample or [dict(SAMPLE[0], double_annotate=False), dict(SAMPLE[1], double_annotate=True)]
        with tempfile.TemporaryDirectory() as folder:
            paths = {}
            for name, rows in (("sample", sample), ("main", main_rows), ("double", double_rows)):
                paths[name] = Path(folder) / f"{name}.jsonl"
                text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                paths[name].write_text(text, encoding="utf-8")
            argv = ["check", "--labels", str(paths["main"]), "--double", str(paths["double"]),
                    "--sample", str(paths["sample"]), "--per-domain", per_domain]
            out = io.StringIO()
            with mock.patch("sys.argv", argv), contextlib.redirect_stdout(out):
                code = checker.main()
        return code, out.getvalue()

    def test_split_files_pass(self):
        code, out = self.run_main(GOOD[:1], GOOD[1:])
        self.assertEqual(code, 0, out)

    def test_double_segment_in_main_file_fails(self):
        code, out = self.run_main(GOOD, GOOD[1:])
        self.assertEqual(code, 1)
        self.assertIn("main.jsonl", out)

    def test_missing_double_segment_fails(self):
        code, out = self.run_main(GOOD[:1], [])
        self.assertEqual(code, 1)
        self.assertIn("double.jsonl: segment_id mismatch", out)

    def test_single_segment_in_double_file_fails(self):
        code, out = self.run_main(GOOD[:1], GOOD)
        self.assertEqual(code, 1)
        self.assertIn("double.jsonl: segment_id mismatch", out)

    def test_domain_quota_counts_both_files_together(self):
        sample = [
            dict(SAMPLE[0], double_annotate=False),
            dict(SAMPLE[0], segment_id="A/1:SEG_2", double_annotate=True),
            dict(SAMPLE[1], double_annotate=False),
            dict(SAMPLE[1], segment_id="B/2:SEG_2", double_annotate=True),
        ]
        main_rows = [row("A/1:SEG_1", []), row("B/2:SEG_1", [])]
        double_rows = [row("A/1:SEG_2", []), row("B/2:SEG_2", [])]
        code, out = self.run_main(main_rows, double_rows, per_domain="2", sample=sample)
        self.assertEqual(code, 0, out)

    def test_malformed_rows_are_reported_not_crashed(self):
        bad_double = [{"segment_id": "B/2:SEG_1", "status": "done", "needs_decision": False, "note": ""}]
        code, out = self.run_main([row("A/1:SEG_1", ["not an entity"])], bad_double)
        self.assertEqual(code, 1)
        self.assertIn("main.jsonl: A/1:SEG_1: entity must be an object", out)
        self.assertIn("double.jsonl: B/2:SEG_1: entities must be a list", out)

    def test_domain_quota_is_checked_across_both_files(self):
        code, out = self.run_main(GOOD[:1], GOOD[1:], per_domain="2")
        self.assertEqual(code, 1)
        self.assertIn("expected 2", out)


if __name__ == "__main__":
    unittest.main()
