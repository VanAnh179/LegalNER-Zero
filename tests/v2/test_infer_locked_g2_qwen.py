import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v2" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InferLockedG2QwenTest(unittest.TestCase):
    def setUp(self):
        self.infer = _load("infer_locked_g2_qwen")
        self.submit = _load("submit_kaggle_g2_qwen")
        self.cascade = _load("build_m3_cascade")

    def test_stratified_subset_is_deterministic_label_free_and_preserves_order(self):
        rows = [{"segment_id": f"pap:{i:04d}", "text": "a " * ((i % 40) + 5)} for i in range(2000)]
        s1 = self.infer.select_stratified_subset(rows, 500, seed=20261213)
        s2 = self.infer.select_stratified_subset(rows, 500, seed=20261213)
        self.assertEqual([r["segment_id"] for r in s1], [r["segment_id"] for r in s2])
        self.assertEqual(len(s1), 500)
        self.assertEqual(len({r["segment_id"] for r in s1}), 500)
        # Original relative order is preserved.
        ids = [int(r["segment_id"].split(":")[1]) for r in s1]
        self.assertEqual(ids, sorted(ids))

    def test_project_raw_and_view3_separates_calibration(self):
        rows = [
            {
                "segment_id": "d1:S1",
                "section_id": "d1:SEC1",
                "text": "Theo đề nghị của Bộ trưởng Bộ Tài chính và cơ quan có thẩm quyền.",
            }
        ]
        raw_out = json.dumps(
            {
                "entities": [
                    {"text": "Bộ trưởng Bộ Tài chính", "label": "CO_QUAN"},
                    {"text": "cơ quan có thẩm quyền", "label": "CO_QUAN"},
                ]
            },
            ensure_ascii=False,
        )
        raw_rows, v3_rows = self.infer.project_raw_and_view3(rows, {"d1:S1": raw_out})
        self.assertEqual(len(raw_rows[0]["entities"]), 2)
        self.assertEqual([e["text"] for e in v3_rows[0]["entities"]], ["Bộ Tài chính"])

    def test_refuses_non_empty_out_dir(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "run_manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.infer.main(
                    [
                        "--inputs-dir",
                        tmp,
                        "--system",
                        "B2",
                        "--out-dir",
                        tmp,
                        "--dry-run",
                    ]
                )

    def test_submit_scripts_compile_and_embed_lock_for_m2_and_b2(self):
        lock = (ROOT / "configs/v2/locked_eval_g2.json").read_text(encoding="utf-8")
        for system in ("M2", "B2"):
            code = self.submit.build_kaggle_qwen_script(
                {"v2/x.py": "X = 1\n"},
                "print('runner')\n",
                lock,
                system=system,
                code_ref="abc1234",
            )
            compile(code, f"<kaggle_g2_{system}>", "exec")
            self.assertIn(f"SYSTEM = '{system}'", code)
            self.assertIn("abc1234", code)
            self.assertIn("adapter_model_sha256", code)

        self.submit.main(
            [
                "--kernel",
                "abcdefgh234/legalner-v2-g2-qwen-m2",
                "--system",
                "M2",
                "--eval-inputs-dataset",
                "abcdefgh234/legalner-v2-g2-eval-inputs",
                "--m2-adapter-kernel",
                "abcdefgh234/legalner-v2-gollie-m2-b2",
                "--dry-run",
            ]
        )
        self.submit.main(
            [
                "--kernel",
                "abcdefgh234/legalner-v2-g2-qwen-b2",
                "--system",
                "B2",
                "--eval-inputs-dataset",
                "abcdefgh234/legalner-v2-g2-eval-inputs",
                "--dry-run",
            ]
        )

    def test_m3_cascade_triggers_and_preserves_easy_m1_rows(self):
        m1_rows = [
            {
                "segment_id": "easy",
                "text": "Bộ Tư pháp chủ trì thực hiện.",
                "entities": [{"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": "CO_QUAN", "score": 0.92}],
            },
            {
                "segment_id": "long_doc",
                "text": "Căn cứ Luật sửa đổi bổ sung một số điều của Luật Xử lý vi phạm hành chính năm 2020 và hướng dẫn.",
                "entities": [],
            },
            {
                "segment_id": "uncertain",
                "text": "Ủy ban nhân dân tỉnh thực hiện.",
                "entities": [{"start": 0, "end": 20, "text": "Ủy ban nhân dân tỉnh", "label": "CO_QUAN", "score": 0.62}],
            },
        ]
        m2_rows = [
            {"segment_id": "easy", "text": m1_rows[0]["text"], "entities": []},
            {
                "segment_id": "long_doc",
                "text": m1_rows[1]["text"],
                "entities": [
                    {
                        "start": 7,
                        "end": 82,
                        "text": m1_rows[1]["text"][7:82],
                        "label": "VAN_BAN",
                    }
                ],
            },
            {
                "segment_id": "uncertain",
                "text": m1_rows[2]["text"],
                "entities": [{"start": 0, "end": 20, "text": "Ủy ban nhân dân tỉnh", "label": "CO_QUAN"}],
            },
        ]
        casc, stats = self.cascade.build_cascade_rows(m1_rows, m2_rows)
        self.assertEqual(stats["kept_m1"], 1)
        self.assertEqual(stats["escalated_to_m2"], 2)
        self.assertEqual(casc[0]["cascade_source"], "M1-full")
        self.assertEqual(len(casc[0]["entities"]), 1)
        self.assertEqual(casc[1]["cascade_source"], "M2")
        self.assertIn("long_doc_cue", casc[1]["cascade_reasons"])
        self.assertEqual(casc[2]["cascade_source"], "M2")
        self.assertIn("near_threshold_span", casc[2]["cascade_reasons"])


if __name__ == "__main__":
    unittest.main()
