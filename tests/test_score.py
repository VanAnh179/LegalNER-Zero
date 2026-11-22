import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from legalner_zero.score import main, read_entities, score


CQ, VB = "CO_QUAN", "VAN_BAN"


def counts(results, label):
    row = results[label]
    return row["tp"], row["fp"], row["fn"]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class ScoreTest(unittest.TestCase):
    def test_exact_match_is_perfect(self):
        gold = {"s1": {(7, 33, VB), (53, 62, CQ)}}
        results = score(gold, {"s1": {(7, 33, VB), (53, 62, CQ)}})

        for label in (CQ, VB):
            self.assertEqual(counts(results, label), (1, 0, 0))
            self.assertEqual(
                (results[label]["precision"], results[label]["recall"], results[label]["f1"]),
                (1.0, 1.0, 1.0),
            )

    def test_wrong_start_or_end_is_both_false_positive_and_false_negative(self):
        gold = {"s1": {(10, 20, CQ)}, "s2": {(10, 20, CQ)}, "s3": {(10, 20, CQ)}}
        pred = {"s1": {(11, 20, CQ)}, "s2": {(10, 19, CQ)}, "s3": {(9, 25, CQ)}}
        results = score(gold, pred)

        self.assertEqual(counts(results, CQ), (0, 3, 3))
        self.assertEqual((results[CQ]["precision"], results[CQ]["recall"], results[CQ]["f1"]), (0.0, 0.0, 0.0))

    def test_wrong_label_on_same_span_hurts_both_labels(self):
        results = score({"s1": {(0, 10, CQ)}}, {"s1": {(0, 10, VB)}})

        self.assertEqual(counts(results, CQ), (0, 0, 1))
        self.assertEqual(counts(results, VB), (0, 1, 0))
        self.assertEqual(results[CQ]["recall"], 0.0)
        self.assertIsNone(results[CQ]["precision"])
        self.assertEqual(results[VB]["precision"], 0.0)
        self.assertIsNone(results[VB]["recall"])

    def test_same_span_in_another_segment_does_not_match(self):
        results = score({"s1": {(0, 10, CQ)}, "s2": set()}, {"s1": set(), "s2": {(0, 10, CQ)}})

        self.assertEqual(counts(results, CQ), (0, 1, 1))

    def test_empty_segments(self):
        both_empty = score({"s1": set(), "s2": set()}, {"s1": set(), "s2": set()})
        for label in (CQ, VB):
            self.assertEqual(counts(both_empty, label), (0, 0, 0))
            self.assertEqual(
                (both_empty[label]["precision"], both_empty[label]["recall"], both_empty[label]["f1"]),
                (None, None, None),
            )

        spurious = score({"s1": set()}, {"s1": {(0, 4, CQ)}})
        self.assertEqual(counts(spurious, CQ), (0, 1, 0))
        self.assertEqual(spurious[CQ]["precision"], 0.0)
        self.assertEqual(spurious[CQ]["f1"], 0.0)

        missed = score({"s1": {(0, 4, VB)}}, {"s1": set()})
        self.assertEqual(counts(missed, VB), (0, 0, 1))
        self.assertEqual(missed[VB]["recall"], 0.0)

    def test_scores_each_label_separately(self):
        gold = {
            "s1": {(0, 5, CQ), (10, 20, CQ), (30, 40, VB)},
            "s2": {(0, 8, VB)},
            "s3": set(),
        }
        pred = {
            "s1": {(0, 5, CQ), (10, 21, CQ), (30, 40, VB)},
            "s2": {(0, 8, VB), (12, 16, VB)},
            "s3": set(),
        }
        results = score(gold, pred)

        self.assertEqual(counts(results, CQ), (1, 1, 1))
        self.assertEqual((results[CQ]["precision"], results[CQ]["recall"], results[CQ]["f1"]), (0.5, 0.5, 0.5))
        self.assertEqual(counts(results, VB), (2, 1, 0))
        self.assertAlmostEqual(results[VB]["precision"], 2 / 3)
        self.assertEqual(results[VB]["recall"], 1.0)
        self.assertAlmostEqual(results[VB]["f1"], 0.8)

    def test_requires_same_segments_in_gold_and_pred(self):
        with self.assertRaises(ValueError):
            score({"s1": set(), "s2": set()}, {"s1": set()})
        with self.assertRaises(ValueError):
            score({"s1": set()}, {"s1": set(), "s2": set()})


class ReadEntitiesTest(unittest.TestCase):
    def read(self, rows):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "labels.jsonl"
            write_jsonl(path, rows)
            return read_entities(path)

    def test_reads_entities_and_empty_segments(self):
        segments = self.read([
            {"segment_id": "s1", "entities": [{"start": 2, "end": 9, "label": CQ}]},
            {"segment_id": "s2", "entities": []},
        ])

        self.assertEqual(segments, {"s1": {(2, 9, CQ)}, "s2": set()})

    def test_rejects_invalid_jsonl_rows(self):
        bad_inputs = [
            [None],
            [{"segment_id": None, "entities": []}],
            [{"segment_id": 123, "entities": []}],
            [{"segment_id": " ", "entities": []}],
            [{"segment_id": "s1", "entities": {}}],
            [{"segment_id": "s1", "entities": None}],
            [{"segment_id": "s1", "entities": [None]}],
            [{"segment_id": "s1", "entities": [{"start": 0, "end": 5, "label": "PER"}]}],
            [{"segment_id": "s1", "entities": [{"start": 5, "end": 5, "label": CQ}]}],
            [{"segment_id": "s1", "entities": [{"start": -1, "end": 5, "label": CQ}]}],
            [{"segment_id": "s1", "entities": [{"start": 0, "end": 5.5, "label": CQ}]}],
            [{"segment_id": "s1", "entities": [{"start": 0, "end": 5}]}],
            [{"segment_id": "s1", "entities": []}, {"segment_id": "s1", "entities": []}],
            [{"entities": []}],
        ]
        for rows in bad_inputs:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.read(rows)


class CommandTest(unittest.TestCase):
    def run_command(self, gold_rows, pred_rows):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "gold.jsonl", gold_rows)
            write_jsonl(root / "pred.jsonl", pred_rows)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["--gold", str(root / "gold.jsonl"), "--pred", str(root / "pred.jsonl")])
            return code, out.getvalue(), err.getvalue()

    def test_prints_one_row_per_label(self):
        entity = {"start": 0, "end": 4, "label": CQ}
        code, out, err = self.run_command(
            [{"segment_id": "s1", "entities": [entity]}, {"segment_id": "s2", "entities": []}],
            [{"segment_id": "s1", "entities": [entity]}, {"segment_id": "s2", "entities": []}],
        )

        self.assertEqual((code, err), (0, ""))
        rows = {line.split()[0]: line.split() for line in out.splitlines()[1:]}
        self.assertEqual(rows[CQ], [CQ, "1", "0", "0", "1.0000", "1.0000", "1.0000"])
        self.assertEqual(rows[VB], [VB, "0", "0", "0", "n/a", "n/a", "n/a"])

    def test_reports_input_errors_with_exit_code_1(self):
        code, out, err = self.run_command(
            [{"segment_id": "s1", "entities": []}],
            [{"segment_id": "s2", "entities": []}],
        )

        self.assertEqual((code, out), (1, ""))
        self.assertIn("segment_id mismatch", err)

    def test_reports_malformed_entity_with_file_and_line(self):
        code, out, err = self.run_command(
            [{"segment_id": "s1", "entities": []}],
            [{"segment_id": "s1", "entities": [None]}],
        )

        self.assertEqual((code, out), (1, ""))
        self.assertIn("pred.jsonl:1: each entity must be a JSON object", err)


if __name__ == "__main__":
    unittest.main()
