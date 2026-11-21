import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_ab_predictions.py"
spec = importlib.util.spec_from_file_location("check_ab_predictions", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

TARGETS = [
    {"segment_id": "d/1:SEG_1", "text": "Căn cứ Nghị định số 1/2020/NĐ-CP;"},
    {"segment_id": "d/1:SEG_2", "text": "Không có gì."},
]


def row(segment_id, text, entities):
    return {"segment_id": segment_id, "text": text, "entities": entities}


def span(start, end, text, label="VAN_BAN", score=0.9):
    return {"start": start, "end": end, "text": text, "label": label, "score": score}


GOOD = [
    row("d/1:SEG_1", TARGETS[0]["text"], [span(7, 32, "Nghị định số 1/2020/NĐ-CP")]),
    row("d/1:SEG_2", TARGETS[1]["text"], []),
]


class CheckPredictionsTest(unittest.TestCase):
    def errors(self, rows):
        return checker.check_predictions("p", rows, TARGETS, 0.5)

    def test_valid_file_passes(self):
        self.assertEqual(self.errors(GOOD), [])

    def test_missing_id_fails(self):
        self.assertTrue(any("mismatch" in e for e in self.errors(GOOD[:1])))

    def test_extra_and_duplicate_id_fail(self):
        extra = GOOD + [row("d/9:SEG_9", "x", [])]
        self.assertTrue(any("mismatch" in e for e in self.errors(extra)))
        self.assertTrue(any("duplicate" in e for e in self.errors(GOOD + GOOD[:1])))

    def test_order_must_follow_targets(self):
        self.assertTrue(any("order" in e for e in self.errors(GOOD[::-1])))

    def test_bad_offsets_fail(self):
        for bad in (span(7, 31, "Nghị định số 1/2020/NĐ-CP"), span(7, 7, ""), span(7, 99, "x"), span(-1, 5, "x")):
            rows = [row("d/1:SEG_1", TARGETS[0]["text"], [bad]), GOOD[1]]
            self.assertTrue(self.errors(rows), bad)

    def test_label_and_score_fail(self):
        for bad in (span(7, 32, "Nghị định số 1/2020/NĐ-CP", label="X"),
                    span(7, 32, "Nghị định số 1/2020/NĐ-CP", score=0.4),
                    span(7, 32, "Nghị định số 1/2020/NĐ-CP", score=1.5)):
            rows = [row("d/1:SEG_1", TARGETS[0]["text"], [bad]), GOOD[1]]
            self.assertTrue(self.errors(rows), bad)

    def test_changed_text_fails(self):
        rows = [row("d/1:SEG_1", "khác", []), GOOD[1]]
        self.assertTrue(any("text differs" in e for e in self.errors(rows)))

    def test_command_line_passes_and_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            targets = folder / "targets.jsonl"
            targets.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in TARGETS) + "\n", encoding="utf-8")
            run = folder / "run"
            run.mkdir()
            for mode in ("a", "b"):
                (run / f"predictions_{mode}.jsonl").write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in GOOD) + "\n", encoding="utf-8")
            summary = {
                "targets": 2, "threshold": 0.5,
                "input_hashes": {"targets_sha256": hashlib.sha256(targets.read_bytes()).hexdigest()},
                "modes": {m: {"entity_count": 1, "inference_seconds": 1.0} for m in ("A", "B")},
            }
            (run / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            base = ["--targets", str(targets), "--run-dir", str(run), "--expected-count", "2"]
            self.assertEqual(checker.main(base), 0)
            self.assertEqual(checker.main(base[:4]), 1)  # default expects 40 targets
            (run / "predictions_b.jsonl").write_text(json.dumps(GOOD[0], ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(checker.main(base), 1)

    def test_summary_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            targets = Path(directory) / "t.jsonl"
            targets.write_text("x\n", encoding="utf-8")
            digest = hashlib.sha256(targets.read_bytes()).hexdigest()
            files = {"A": GOOD, "B": GOOD}

            def summary(**change):
                value = {"targets": 2, "threshold": 0.5, "input_hashes": {"targets_sha256": digest},
                         "modes": {m: {"entity_count": 1, "inference_seconds": 1.5} for m in ("A", "B")}}
                value.update(change)
                return value

            def errors(value):
                return checker.check_summary(value, targets, files, 0.5)

            self.assertEqual(errors(summary()), [])
            for bad in (summary(threshold=0), summary(threshold=None), summary(input_hashes=None), summary(targets=39)):
                self.assertTrue(errors(bad), bad)
            for seconds in (True, -5, 0, float("nan"), None):
                modes = {m: {"entity_count": 1, "inference_seconds": seconds} for m in ("A", "B")}
                self.assertTrue(errors(summary(modes=modes)), seconds)
            modes = {m: {"entity_count": True, "inference_seconds": 1.0} for m in ("A", "B")}
            self.assertTrue(errors(summary(modes=modes)))


if __name__ == "__main__":
    unittest.main()
