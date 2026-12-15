import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class V2RunnersTest(unittest.TestCase):
    def test_distill_dry_run_outputs_tier_counts_and_raw_runs(self):
        runner = _load_script("scripts/v2/run_view1_teacher_qwen7b.py", "run_view1_teacher_qwen7b")
        config = json.loads((ROOT / "configs/v2/distill_qwen7b_0shot.json").read_text(encoding="utf-8"))
        train_cands = [
            {
                "segment_id": "d1:S1",
                "sample_id": "d1",
                "domain": "Thuong_mai",
                "heading": "Điều 1. Quy định chung",
                "text": "Theo đề nghị của Bộ trưởng Bộ Tài chính và Nghị định số 100/2015/NĐ-CP.",
                "en_text": "At the proposal of the Minister of Finance and Decree No. 100/2015/ND-CP.",
                "mock_entities": [
                    {"text": "Bộ trưởng Bộ Tài chính", "label": "CO_QUAN", "en_gloss": "Ministry of Finance"},
                    {"text": "Nghị định số 100/2015/NĐ-CP", "label": "VAN_BAN", "en_gloss": "Decree 100/2015/ND-CP"},
                ],
            }
        ]
        dev_cands = [
            {
                "segment_id": "d2:S1",
                "sample_id": "d2",
                "domain": "Lao_dong",
                "heading": "Điều 2. Thi hành",
                "text": "Bộ Tư pháp hướng dẫn thực hiện.",
                "en_text": "The Ministry of Justice guides implementation.",
                "mock_entities": [{"text": "Bộ Tư pháp", "label": "CO_QUAN", "en_gloss": "Ministry of Justice"}],
            }
        ]
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            summary = runner.run_distillation(train_cands, dev_cands, config, out_dir, dry_run=True)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["silver_train_entities_by_label"], {"CO_QUAN": 1, "VAN_BAN": 1})
            self.assertEqual(summary["silver_train_entities_by_tier"]["high"], 2)
            self.assertEqual(summary["silver_dev_entities_by_label"], {"CO_QUAN": 1, "VAN_BAN": 0})
            self.assertIn("boundary_overshoot", summary["hard_negatives_by_type"])
            raw_lines = [
                json.loads(ln)
                for ln in (out_dir / "view1_raw_runs.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(raw_lines), 2)
            self.assertEqual(len(raw_lines[0]["runs"]), int(config["self_consistency_runs"]))

    def test_distill_kaggle_submitter_dry_run(self):
        submitter = _load_script("scripts/v2/submit_kaggle_v2_distill.py", "submit_kaggle_v2_distill")
        submitter.main(
            [
                "--kernel",
                "honghaco/legalner-v2-distill",
                "--candidates-dataset",
                "honghaco/legalner-v2-silver-candidates",
                "--dry-run",
            ]
        )

    def test_smoke_gliner2_normalization_guard_and_recommendation(self):
        smoke = _load_script("scripts/v2/smoke_test_gliner_silver_dev.py", "smoke_test_gliner_silver_dev")
        text = "Bộ Tài chính ban hành Thông tư số 12/2021/TT-BTC."
        raw_gliner2 = {
            "entities": {
                "government agency or official organization": [{"text": "Bộ Tài chính", "start": 0, "end": 12}],
                "Vietnamese legal document citation or treaty name": ["Thông tư số 12/2021/TT-BTC"],
            }
        }
        spans = smoke.normalize_gliner2_entities(text, raw_gliner2)
        self.assertIn((0, 12, "CO_QUAN"), spans)
        self.assertIn((text.index("Thông tư"), text.index("."), "VAN_BAN"), spans)

        with self.assertRaisesRegex(ValueError, "Zero-shot purity violation"):
            smoke.verify_not_human_eval_split(Path("data/annotations/dev_sample_40.jsonl"), [])

        rec = smoke._select_recommendation(
            [
                {
                    "model_id": "urchade/gliner_multi-v2.1",
                    "infer_seconds": 12.0,
                    "scores": {"CO_QUAN": {"f1": 0.45}, "VAN_BAN": {"f1": 0.72}},
                    "micro": {"f1": 0.61},
                },
                {
                    "model_id": "fastino/gliner2-base-v1",
                    "infer_seconds": 9.0,
                    "scores": {"CO_QUAN": {"f1": 0.52}, "VAN_BAN": {"f1": 0.78}},
                    "micro": {"f1": 0.68},
                },
            ]
        )
        self.assertEqual(rec["selected_model"], "fastino/gliner2-base-v1")

    def test_smoke_kaggle_submitter_dry_run(self):
        submitter = _load_script("scripts/v2/submit_kaggle_v2_smoke_gliner.py", "submit_kaggle_v2_smoke_gliner")
        submitter.main(
            [
                "--kernel",
                "honghaco/legalner-v2-smoke-gliner",
                "--distill-kernel",
                "honghaco/legalner-v2-distill",
                "--dry-run",
            ]
        )


if __name__ == "__main__":
    unittest.main()
