import copy
import json
from pathlib import Path
import tempfile
import unittest

from legalner_zero.v2.locked_eval import (
    build_tier_a_rows,
    gliner_run_plan,
    load_locked_config,
    sha256_file,
    slice_predictions,
    strip_gold,
    subset_runs,
    verify_inputs,
    write_jsonl,
    write_sha256sums,
)

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "configs/v2/locked_eval_g2.json"


def _write_config(directory: Path, config: dict) -> Path:
    path = directory / "lock.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class LockedConfigTest(unittest.TestCase):
    def setUp(self):
        self.config = load_locked_config(LOCK)

    def test_zero_shot_boundary(self):
        self.assertEqual(self.config["zero_shot_purity"], {"n_train_human": 0, "k_prompt_shots": 0, "n_val_human": 0})

    def test_locked_systems(self):
        systems = self.config["systems"]
        self.assertEqual(systems["M1-full"]["context_mode"], "no_context")
        self.assertEqual(systems["M1-full"]["thresholds"], {"CO_QUAN": 0.60, "VAN_BAN": 0.45})
        self.assertTrue(systems["M1-full"]["primary"])
        self.assertEqual(systems["B1"]["model"]["hf_repo"], "urchade/gliner_multi-v2.1")
        self.assertEqual(systems["B1"]["thresholds"], {"CO_QUAN": 0.5, "VAN_BAN": 0.5})
        self.assertEqual(systems["M2"]["adapter"]["epoch"], 3)
        self.assertEqual(systems["M2"]["context_mode"], "heading_only")
        self.assertEqual(systems["M2"]["variants"], ["raw", "view3"])
        self.assertEqual(systems["B2"]["base_model"], "Qwen/Qwen2.5-14B-Instruct")
        self.assertIsNone(systems["B2"]["adapter"])

    def test_gold_hashes_match_the_repo_annotations(self):
        for split in ("dev40", "test120"):
            spec = self.config["gold"][split]
            self.assertEqual(sha256_file(ROOT / spec["file"]), spec["sha256"])

    def test_selection_data_is_silver_only(self):
        self.assertEqual(
            set(self.config["selection_data"]) - {"note"},
            {"silver_train.jsonl", "silver_train_mono.jsonl", "silver_dev.jsonl"},
        )

    def test_rejects_human_validation(self):
        bad = copy.deepcopy(self.config)
        bad["zero_shot_purity"]["n_val_human"] = 40
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_locked_config(_write_config(Path(tmp), bad))

    def test_rejects_wrong_family_in_run_plan(self):
        bad = copy.deepcopy(self.config)
        bad["runs"]["gliner"]["systems"].append("M2")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_locked_config(_write_config(Path(tmp), bad))

    def test_gliner_run_plan(self):
        runs = gliner_run_plan(self.config)
        ids = [run["run_id"] for run in runs]
        self.assertEqual(len(ids), len(set(ids)))
        # 4 systems x (dev40, test120, PAP full, IntLawNER) + 4 ablation modes x (dev40, test120)
        self.assertEqual(len(runs), 4 * 4 + 4 * 2)
        ablation = [run for run in runs if run["context_mode"] != "no_context"]
        self.assertTrue(all(run["system"] == "M1-full" and run["tier"] == "tier_a" for run in ablation))
        self.assertTrue(all(run["thresholds"] == {"CO_QUAN": 0.60, "VAN_BAN": 0.45} for run in ablation))
        self.assertNotIn("pap_ner_test_2000", {run["input"] for run in runs})
        self.assertEqual(
            {(s["input"], s["subset_of"]) for s in subset_runs(self.config, ["tier_b"])},
            {("pap_ner_test_2000", "pap_ner_test_full"), ("pap_ner_mt_200", "pap_ner_test_full")},
        )


class EvalInputTest(unittest.TestCase):
    def test_tier_a_rows_take_context_and_drop_gold(self):
        segments = [
            {"segment_id": "D/1:SEG_000002", "section_id": "D/1:SEG_000000", "heading": "Điều 1. Phạm vi",
             "kind": "body", "text": "Bộ Tư pháp hướng dẫn.", "start": "10", "double_annotate": "False"},
        ]
        audits = [
            {"segment_id": "D/1:SEG_000002", "section_id": "D/1:SEG_000000", "heading": "Điều 1.",
             "before": {"segment_id": "D/1:SEG_000001", "text": "Câu trước."}, "after": None},
        ]
        rows = build_tier_a_rows(segments, audits)
        self.assertEqual(rows[0]["heading"], "Điều 1. Phạm vi")
        self.assertEqual(rows[0]["before"], "Câu trước.")
        self.assertEqual(rows[0]["after"], "")
        self.assertNotIn("start", rows[0])
        audits[0]["section_id"] = "D/1:SEG_000009"
        with self.assertRaises(ValueError):
            build_tier_a_rows(segments, audits)

    def test_strip_gold(self):
        rows = strip_gold([{"segment_id": "x", "text": "a", "entities": [{"start": 0, "end": 1, "label": "VAN_BAN"}]}])
        self.assertEqual(rows, [{"segment_id": "x", "text": "a"}])

    def _config_for(self, directory: Path, rows: dict[str, list[dict]]) -> dict:
        tier = {}
        for name, data in rows.items():
            write_jsonl(directory / f"{name}.jsonl", data)
            tier[name] = {"file": f"{name}.jsonl", "rows": len(data), "sha256": sha256_file(directory / f"{name}.jsonl")}
        return {"eval_inputs": {"tier_b": tier}}

    def test_verify_inputs_checks_hash_gold_and_subset(self):
        full = [{"segment_id": "a", "text": "x"}, {"segment_id": "b", "text": "y"}]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = self._config_for(directory, {"full": full, "sub": [full[1]]})
            config["eval_inputs"]["tier_b"]["sub"]["subset_of"] = "full"
            self.assertEqual(set(verify_inputs(config, directory)), {"full", "sub"})

            config["eval_inputs"]["tier_b"]["sub"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_inputs(config, directory)

            config = self._config_for(directory, {"full": full, "sub": [{"segment_id": "b", "text": "changed"}]})
            config["eval_inputs"]["tier_b"]["sub"]["subset_of"] = "full"
            with self.assertRaises(ValueError):
                verify_inputs(config, directory)

            config = self._config_for(directory, {"full": [{"segment_id": "a", "text": "x", "entities": []}]})
            with self.assertRaises(ValueError):
                verify_inputs(config, directory)

    def test_slice_predictions_follows_subset_order(self):
        preds = [{"segment_id": "a", "entities": []}, {"segment_id": "b", "entities": [1]}]
        self.assertEqual(slice_predictions(preds, [{"segment_id": "b"}, {"segment_id": "a"}]), [preds[1], preds[0]])

    def test_sha256sums(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "sub").mkdir()
            (directory / "sub/p.jsonl").write_text("{}\n", encoding="utf-8")
            (directory / "log.json").write_text("{}", encoding="utf-8")
            target = write_sha256sums(directory)
            lines = target.read_text(encoding="utf-8").splitlines()
            self.assertEqual([line.split("  ")[1] for line in lines], ["log.json", "sub/p.jsonl"])
            self.assertEqual(lines[1].split("  ")[0], sha256_file(directory / "sub/p.jsonl"))
            write_sha256sums(directory)
            self.assertNotIn("SHA256SUMS.txt", target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
