import json
import random
import tempfile
import unittest
from pathlib import Path

from legalner_zero.score import score as exact_score
from legalner_zero.v2.score_extended import (
    check_file,
    iou,
    iou_matches,
    main,
    paired_bootstrap,
    restrict_labels,
    score_extended,
)

CQ, VB = "CO_QUAN", "VAN_BAN"


def _random_corpus(rng: random.Random, n: int = 40) -> tuple[dict, dict]:
    gold, pred = {}, {}
    for i in range(n):
        g, p = set(), set()
        for _ in range(rng.randint(0, 3)):
            start = rng.randint(0, 80)
            span = (start, start + rng.randint(1, 15), rng.choice((CQ, VB)))
            g.add(span)
            roll = rng.random()
            if roll < 0.5:
                p.add(span)
            elif roll < 0.7:
                p.add((span[0] + rng.randint(0, 3), span[1] + rng.randint(0, 3), span[2]))
        if rng.random() < 0.3:
            start = rng.randint(0, 80)
            p.add((start, start + 5, rng.choice((CQ, VB))))
        gold[f"s{i}"], pred[f"s{i}"] = g, p
    return gold, pred


class ExactCompatibilityTest(unittest.TestCase):
    def test_exact_counts_equal_score_py(self):
        rng = random.Random(7)
        for _ in range(20):
            gold, pred = _random_corpus(rng)
            ours, ref = score_extended(gold, pred), exact_score(gold, pred)
            for label in (CQ, VB):
                for key in ("tp", "fp", "fn", "precision", "recall", "f1"):
                    self.assertEqual(ours[label]["exact"][key], ref[label][key])

    def test_segment_mismatch_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "segment_id mismatch"):
            score_extended({"a": set()}, {"b": set()})


class SpanIoUTest(unittest.TestCase):
    def test_iou_values(self):
        self.assertAlmostEqual(iou((0, 10, CQ), (2, 10, CQ)), 0.8)
        self.assertAlmostEqual(iou((0, 10, CQ), (8, 20, CQ)), 0.1)
        self.assertEqual(iou((0, 5, CQ), (5, 9, CQ)), 0.0)

    def test_threshold_and_label(self):
        gold = {"s": {(0, 10, CQ), (20, 30, VB)}}
        pred = {"s": {(0, 8, CQ), (20, 24, VB), (40, 45, CQ)}}
        result = score_extended(gold, pred, threshold=0.5)
        self.assertEqual(result[CQ]["iou"]["tp"], 1)  # IoU 0.8
        self.assertEqual(result[VB]["iou"]["tp"], 0)  # IoU 0.4
        self.assertEqual(result["micro"]["iou"]["fp"], 2)
        self.assertEqual(result["micro"]["exact"]["tp"], 0)
        self.assertEqual(score_extended({"s": {(0, 10, CQ)}}, {"s": {(0, 10, VB)}})["micro"]["iou"]["tp"], 0)

    def test_one_to_one_highest_iou_first(self):
        matches = iou_matches({(0, 10, CQ)}, {(0, 9, CQ), (1, 10, CQ), (0, 10, CQ)}, 0.5)
        self.assertEqual(matches, [((0, 10, CQ), (0, 10, CQ))])

    def test_iou_tp_never_below_exact_tp(self):
        rng = random.Random(11)
        for _ in range(20):
            gold, pred = _random_corpus(rng)
            result = score_extended(gold, pred)
            self.assertGreaterEqual(result["micro"]["iou"]["tp"], result["micro"]["exact"]["tp"])


class ErrorBreakdownTest(unittest.TestCase):
    def test_three_error_types(self):
        gold = {"s": {(0, 10, CQ), (20, 30, VB), (50, 60, CQ)}}
        pred = {"s": {(0, 10, CQ), (20, 26, VB), (70, 75, CQ), (50, 60, VB)}}
        errors = score_extended(gold, pred)["micro"]["errors"]
        # (20,26) boundary; (70,75) spurious; (50,60,VB) spurious with wrong label; gold (50,60,CQ) missed.
        self.assertEqual(errors["fp_boundary"], 1)
        self.assertEqual(errors["fp_spurious"], 2)
        self.assertEqual(errors["fp_spurious_wrong_label"], 1)
        self.assertEqual(errors["fn_missed"], 1)
        self.assertEqual(errors["fn_boundary"], 1)

    def test_breakdown_adds_up_to_exact_counts(self):
        rng = random.Random(3)
        for _ in range(20):
            gold, pred = _random_corpus(rng)
            micro = score_extended(gold, pred)["micro"]
            e = micro["errors"]
            self.assertEqual(e["fp_spurious"] + e["fp_boundary"], micro["exact"]["fp"])
            self.assertEqual(e["fn_missed"] + e["fn_boundary"], micro["exact"]["fn"])


class BootstrapTest(unittest.TestCase):
    def test_identical_systems_have_zero_difference(self):
        gold, pred = _random_corpus(random.Random(5))
        out = paired_bootstrap(gold, pred, dict(pred), n_resamples=200)
        entry = out["metrics"]["exact_micro_f1"]
        self.assertEqual((entry["B_minus_A"]["low"], entry["B_minus_A"]["high"]), (0.0, 0.0))
        self.assertEqual(entry["p_B_not_better"], 1.0)

    def test_perfect_system_and_determinism(self):
        gold, _ = _random_corpus(random.Random(9))
        out = paired_bootstrap(gold, gold, n_resamples=100)
        ci = out["metrics"]["iou_micro_f1"]["A"]
        self.assertEqual((ci["low"], ci["high"]), (1.0, 1.0))
        gold, pred = _random_corpus(random.Random(9))
        self.assertEqual(paired_bootstrap(gold, pred, n_resamples=50), paired_bootstrap(gold, pred, n_resamples=50))

    def test_ci_contains_point_estimate_and_better_system_wins(self):
        gold, pred = _random_corpus(random.Random(13), n=200)
        point = score_extended(gold, pred)["micro"]["exact"]["f1"]
        out = paired_bootstrap(gold, pred, gold, n_resamples=300)
        ci = out["metrics"]["exact_micro_f1"]["A"]
        self.assertLessEqual(ci["low"], point)
        self.assertGreaterEqual(ci["high"], point)
        self.assertGreater(out["metrics"]["exact_micro_f1"]["B_minus_A"]["low"], 0)
        self.assertEqual(out["metrics"]["exact_micro_f1"]["p_B_not_better"], 0.0)


class RestrictLabelsTest(unittest.TestCase):
    def test_other_label_is_ignored_not_counted_as_fp(self):
        gold = {"s": {(0, 10, VB)}}
        pred = {"s": {(0, 10, VB), (20, 30, CQ)}}
        micro = score_extended(restrict_labels(gold, (VB,)), restrict_labels(pred, (VB,)))["micro"]["exact"]
        self.assertEqual((micro["tp"], micro["fp"], micro["fn"]), (1, 0, 0))


class CheckFileAndCliTest(unittest.TestCase):
    def _write(self, folder: Path, name: str, rows: list[dict]) -> Path:
        path = folder / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return path

    def test_check_file_finds_slice_and_overlap_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = self._write(Path(tmp), "good.jsonl", [
                {"segment_id": "a", "text": "Bộ Tư pháp ký.", "entities": [{"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": CQ}]},
            ])
            bad = self._write(Path(tmp), "bad.jsonl", [
                {"segment_id": "a", "text": "Bộ Tư pháp ký.", "entities": [
                    {"start": 0, "end": 9, "text": "Bộ Tư pháp", "label": CQ},
                    {"start": 3, "end": 10, "label": CQ},
                ]},
            ])
            self.assertEqual(check_file(good)["problems"], {})
            self.assertEqual(check_file(bad)["problems"], {"slice_mismatch": 1, "overlap": 1})

    def test_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            gold = self._write(folder, "gold.jsonl", [
                {"segment_id": "a", "entities": [{"start": 0, "end": 10, "label": CQ}]},
                {"segment_id": "b", "entities": []},
            ])
            pred = self._write(folder, "pred.jsonl", [
                {"segment_id": "a", "entities": [{"start": 0, "end": 8, "label": CQ}]},
                {"segment_id": "b", "entities": []},
            ])
            out = folder / "out.json"
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["--gold", str(gold), "--pred", str(pred), "--bootstrap", "20", "--json-out", str(out)])
            self.assertEqual(code, 0)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["A"]["micro"]["iou"]["tp"], 1)
            self.assertEqual(result["A"]["micro"]["errors"]["fp_boundary"], 1)
            self.assertIn("exact_micro_f1", result["bootstrap"]["metrics"])


if __name__ == "__main__":
    unittest.main()
