import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v2" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AGENCY = "government agency or official organization"
DOC = "Vietnamese legal document citation or treaty name"


class FakeGLiNER:
    """predict_entities stand-in: returns fixed spans of the window above the requested floor."""

    def __init__(self, spans):
        self.spans = spans
        self.floors = []

    def predict_entities(self, text, labels, threshold=0.5):
        self.floors.append(threshold)
        out = []
        for surface, label, score in self.spans:
            start = text.find(surface)
            while start >= 0 and score >= threshold:
                out.append({"start": start, "end": start + len(surface), "label": label, "score": score})
                start = text.find(surface, start + 1)
        return out


class PredictLockedTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load("infer_locked_g2_gliner")

    def test_per_label_thresholds(self):
        model = FakeGLiNER([("Bộ Tư pháp", AGENCY, 0.58), ("Luật Đất đai", DOC, 0.47), ("Chính phủ", AGENCY, 0.61)])
        rows = [{"segment_id": "s1", "text": "Chính phủ và Bộ Tư pháp theo Luật Đất đai."}]
        preds = self.mod.predict_locked(model, rows, label_style="en_desc", context_mode="no_context",
                                        thresholds={"CO_QUAN": 0.60, "VAN_BAN": 0.45})
        self.assertEqual([(e["text"], e["label"]) for e in preds[0]["entities"]],
                         [("Chính phủ", "CO_QUAN"), ("Luật Đất đai", "VAN_BAN")])
        self.assertEqual(model.floors, [0.25])
        self.assertEqual(self.mod.check_offsets(preds), 0)

    def test_context_window_spans_are_mapped_back_to_the_target(self):
        model = FakeGLiNER([("Bộ Tư pháp", AGENCY, 0.9)])
        rows = [{"segment_id": "s1", "text": "Bộ Tư pháp hướng dẫn.", "heading": "Điều 2. Bộ Tư pháp",
                 "before": "", "after": ""}]
        preds = self.mod.predict_locked(model, rows, label_style="en_desc", context_mode="heading_only",
                                        thresholds={"CO_QUAN": 0.5, "VAN_BAN": 0.5})
        # The heading copy lies outside the target and is dropped; the target copy keeps target offsets.
        self.assertEqual([(e["start"], e["end"], e["text"]) for e in preds[0]["entities"]], [(0, 10, "Bộ Tư pháp")])

    def test_refuses_a_second_run_into_the_same_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "run_manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.mod.main(["--inputs-dir", tmp, "--out-dir", tmp])


class SubmitScriptTest(unittest.TestCase):
    def test_kernel_script_compiles_and_carries_the_lock(self):
        mod = _load("submit_kaggle_g2_gliner")
        lock = (ROOT / "configs/v2/locked_eval_g2.json").read_text(encoding="utf-8")
        code = mod.build_kaggle_script({"v2/x.py": "X = 1\n"}, {"infer_locked_g2_gliner.py": ""}, lock, "abc1234")
        compile(code, "<kernel>", "exec")
        self.assertIn("gliner==0.2.30", code)
        self.assertIn("zip_sha256", code)
        self.assertIn("abc1234", code)


if __name__ == "__main__":
    unittest.main()
