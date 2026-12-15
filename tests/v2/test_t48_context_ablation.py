import importlib.util
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v2" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seg(sid, start, text, *, section="S1", heading="Điều 1. Phạm vi", kind="body"):
    return {"segment_id": sid, "start": start, "end": start + len(text), "text": text,
            "section_id": section, "heading": heading, "kind": kind}


class ContextFieldsTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load("build_silver_dev_context")

    def test_neighbors_come_from_same_section_edge_sentences(self):
        doc = [
            _seg("a", 0, "Câu đầu. Câu cuối của đoạn trước."),
            _seg("b", 40, "Đoạn đích có Bộ Tư pháp."),
            _seg("c", 80, "Câu kế tiếp. Câu nữa."),
            _seg("d", 120, "Điều khác.", section="S2", heading="Điều 2. Khác"),
        ]
        rows = [{"segment_id": "b", "text": doc[1]["text"], "heading": "Điều 1. Phạm vi",
                 "entities": [{"start": 13, "end": 23, "label": "CO_QUAN"}]}]
        out, stats = self.mod.build_context_rows(rows, {"doc": doc})
        self.assertEqual(out[0]["before"], "Câu cuối của đoạn trước.")
        self.assertEqual(out[0]["after"], "Câu kế tiếp.")
        self.assertEqual(out[0]["entities"], rows[0]["entities"])
        self.assertEqual(stats["with_before"], 1)

    def test_no_neighbor_across_sections_or_signature(self):
        doc = [
            _seg("a", 0, "Câu khác mục.", section="S0"),
            _seg("b", 20, "Đoạn đích."),
            _seg("c", 40, "Ký tên.", kind="signature"),
        ]
        rows = [{"segment_id": "b", "text": "Đoạn đích.", "heading": "Điều 1. Phạm vi", "entities": []}]
        out, _ = self.mod.build_context_rows(rows, {"doc": doc})
        self.assertEqual((out[0]["before"], out[0]["after"]), ("", ""))

    def test_text_mismatch_is_rejected(self):
        doc = [_seg("b", 0, "Văn bản gốc.")]
        rows = [{"segment_id": "b", "text": "Văn bản khác.", "heading": "Điều 1. Phạm vi", "entities": []}]
        with self.assertRaises(ValueError):
            self.mod.build_context_rows(rows, {"doc": doc})


class ThresholdSweepTest(unittest.TestCase):
    def setUp(self):
        # The ablation script imports the GLiNER trainer only for inference; stub it for this stdlib test.
        sys.modules.setdefault("train_gliner_v2", types.SimpleNamespace(_predict_row_with_context=None))
        self.mod = _load("eval_gliner_context_ablation")

    def test_independent_taus_and_joint_grid(self):
        gold = {"s1": {(0, 5, "CO_QUAN"), (10, 20, "VAN_BAN")}, "s2": set()}
        scored = {
            "s1": [
                {"start": 0, "end": 5, "label": "CO_QUAN", "score": 0.62},
                {"start": 10, "end": 20, "label": "VAN_BAN", "score": 0.34},
            ],
            "s2": [
                {"start": 1, "end": 4, "label": "CO_QUAN", "score": 0.55},
                {"start": 6, "end": 9, "label": "VAN_BAN", "score": 0.31},
            ],
        }
        grid = (0.30, 0.40, 0.50, 0.60, 0.70)
        res = self.mod.sweep_mode(gold, scored, grid)
        self.assertEqual(res["tuned_thresholds"], {"CO_QUAN": 0.6, "VAN_BAN": 0.3})
        self.assertEqual(res["tuned"]["CO_QUAN"]["exact"]["f1"], 1.0)
        self.assertEqual(res["joint_grid_best"]["CO_QUAN"], 0.6)
        # tau=0.5: CO_QUAN s1 (TP) and s2 (FP) kept, VAN_BAN dropped (FN) -> F1 = 2/(2+1+1).
        self.assertAlmostEqual(res["fixed_0_5"]["micro"]["exact"]["f1"], 0.5)
        self.assertEqual(len(res["per_label_curves"]["VAN_BAN"]), len(grid))

    def test_apply_thresholds_per_label(self):
        scored = {"s": [{"start": 0, "end": 2, "label": "CO_QUAN", "score": 0.5},
                        {"start": 3, "end": 5, "label": "VAN_BAN", "score": 0.5}]}
        kept = self.mod.apply_thresholds(scored, {"CO_QUAN": 0.4, "VAN_BAN": 0.6})
        self.assertEqual(kept, {"s": {(0, 2, "CO_QUAN")}})


if __name__ == "__main__":
    unittest.main()
