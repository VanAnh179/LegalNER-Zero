import importlib.util
from pathlib import Path
import unittest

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
        self.assertTrue(any("pending_decision" in e for e in self.errors(pending)))
        ok = [GOOD[0], row("B/2:SEG_1", [], status="pending_decision", flagged=True, note="x")]
        self.assertEqual(self.errors(ok), [])

    def test_unknown_status_fails(self):
        bad = [GOOD[0], row("B/2:SEG_1", [], status="maybe")]
        self.assertTrue(any("unknown status" in e for e in self.errors(bad)))


if __name__ == "__main__":
    unittest.main()
