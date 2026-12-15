import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from legalner_zero.v2.gollie_training import (
    build_gollie_sft_dataset,
    decode_and_project_gollie_output,
    format_gollie_target_json,
    mask_prompt_labels,
)


ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class GoLLIEQLoRATest(unittest.TestCase):
    def test_sft_dataset_retains_all_empty_hard_negative_segments_and_enforces_purity(self):
        rows = [
            {
                "segment_id": "d1:S1",
                "sample_id": "d1",
                "domain": "Quyen_dan_su",
                "heading": "Điều 1. Phạm vi",
                "text": "Bộ Tư pháp ban hành Thông tư số 12/2021/TT-BTP.",
                "entities": [
                    {"start": 20, "end": 46, "text": "Thông tư số 12/2021/TT-BTP", "label": "VAN_BAN", "consensus_tier": "high"},
                    {"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": "CO_QUAN", "consensus_tier": "medium"},
                ],
                "hard_negatives": [],
            },
            {
                "segment_id": "d2:S1",
                "sample_id": "d2",
                "domain": "Quyen_dan_su",
                "heading": "Điều 2. Tổ chức",
                "text": "Cơ quan có thẩm quyền xem xét theo Nghị định này.",
                "entities": [],
                "hard_negatives": [
                    {"start": 0, "end": 21, "text": "Cơ quan có thẩm quyền", "label": "CO_QUAN", "negative_type": "generic_agency_exclusion"},
                    {"start": 35, "end": 48, "text": "Nghị định này", "label": "VAN_BAN", "negative_type": "generic_or_self_doc"},
                ],
            },
            {
                "segment_id": "d3:S1",
                "sample_id": "d3",
                "domain": "Quyen_dan_su",
                "heading": "Điều 3. Hiệu lực",
                "text": "Quy định này áp dụng thống nhất trong cả nước.",
                "entities": [],
                "hard_negatives": [],
            },
        ]

        # Even if plain empty segments are capped to 0, empty segments with hard_negatives MUST be 100% retained.
        examples, stats = build_gollie_sft_dataset(
            rows,
            context_mode="heading_only",
            high_weight=1.0,
            medium_weight=0.5,
            keep_all_empty=False,
            max_plain_empty_ratio=0.0,
        )
        self.assertEqual(stats["positive_segments"], 1)
        self.assertEqual(stats["empty_with_hard_negatives_total"], 1)
        self.assertEqual(stats["empty_with_hard_negatives_kept"], 1)
        self.assertEqual(stats["plain_empty_kept"], 0)
        self.assertEqual(len(examples), 2)

        by_id = {e["segment_id"]: e for e in examples}
        # Target JSON preserves start-offset order (Bộ Tư pháp before Thông tư).
        self.assertEqual(
            json.loads(by_id["d1:S1"]["target_json"]),
            {"entities": [{"text": "Bộ Tư pháp", "label": "CO_QUAN"}, {"text": "Thông tư số 12/2021/TT-BTP", "label": "VAN_BAN"}]},
        )
        self.assertEqual(by_id["d1:S1"]["sample_weight"], 0.75)
        self.assertEqual(by_id["d2:S1"]["target_json"], '{"entities": []}')

    def test_mask_prompt_labels_masks_only_prompt_tokens(self):
        labels = mask_prompt_labels([10, 11, 12, 20, 21], prompt_len=3)
        self.assertEqual(labels, [-100, -100, -100, 20, 21])
        with self.assertRaises(ValueError):
            mask_prompt_labels([10, 11], prompt_len=5)

    def test_decode_and_project_handles_accented_lowercase_and_optional_view3(self):
        text = "Theo đề nghị của Bộ trưởng Bộ Tài chính đã ban hành và cơ quan có thẩm quyền phối hợp."
        raw = json.dumps(
            {
                "entities": [
                    {"text": "Bộ trưởng Bộ Tài chính", "label": "CO_QUAN"},
                    {"text": "cơ quan có thẩm quyền", "label": "CO_QUAN"},
                ]
            },
            ensure_ascii=False,
        )
        raw_proj = decode_and_project_gollie_output(raw, text, apply_view3=False)
        self.assertEqual(len(raw_proj), 2)
        for s in raw_proj:
            self.assertEqual(text[s["start"] : s["end"]], s["text"])

        v3_proj = decode_and_project_gollie_output(raw, text, apply_view3=True)
        self.assertEqual(len(v3_proj), 1)
        self.assertEqual(v3_proj[0]["text"], "Bộ Tài chính")
        self.assertEqual(text[v3_proj[0]["start"] : v3_proj[0]["end"]], "Bộ Tài chính")

    def test_train_infer_and_kaggle_submitter_dry_runs(self):
        trainer = _load_script("scripts/v2/train_gollie_qlora.py", "train_gollie_qlora")
        infer = _load_script("scripts/v2/infer_gollie_v2.py", "infer_gollie_v2")
        submitter = _load_script("scripts/v2/submit_kaggle_v2_train_gollie.py", "submit_kaggle_v2_train_gollie")
        config = json.loads((ROOT / "configs/v2/train_gollie_qlora.json").read_text(encoding="utf-8"))

        sample_rows = [
            {
                "segment_id": "d1:S1",
                "sample_id": "d1",
                "domain": "Quyen_dan_su",
                "heading": "Điều 1. Quy định",
                "text": "Bộ Tư pháp hướng dẫn thi hành Luật Đất đai.",
                "entities": [
                    {"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": "CO_QUAN", "consensus_tier": "high"},
                    {"start": 30, "end": 42, "text": "Luật Đất đai", "label": "VAN_BAN", "consensus_tier": "high"},
                ],
                "hard_negatives": [],
            },
            {
                "segment_id": "d2:S1",
                "sample_id": "d2",
                "domain": "Quyen_dan_su",
                "heading": "Điều 2. Loại trừ",
                "text": "Cơ quan nhà nước thực hiện theo Nghị định này.",
                "entities": [],
                "hard_negatives": [{"start": 0, "end": 16, "text": "Cơ quan nhà nước", "label": "CO_QUAN", "negative_type": "generic_agency_exclusion"}],
            },
        ]
        with TemporaryDirectory() as tmp:
            summary = trainer.train_gollie_qlora(sample_rows, sample_rows, config, Path(tmp) / "gollie", dry_run=True)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["base_model"], "Qwen/Qwen2.5-3B-Instruct")
            self.assertEqual(summary["lora"]["r"], 16)
            self.assertEqual(summary["lora"]["alpha"], 32)
            self.assertEqual(summary["epochs"], 3)
            self.assertEqual(config["max_seq_length"], 3072)
            self.assertEqual(summary["roundtrip_offset_mismatches"], 0)
            self.assertEqual(summary["sft_stats"]["empty_with_hard_negatives_kept"], 1)

            preds, inf_summary = infer.run_gollie_inference(sample_rows, dry_run=True)
            self.assertEqual(inf_summary["segments"], 2)
            self.assertEqual(inf_summary["predicted_entities"], 2)
            self.assertEqual(preds[0]["entities"][0]["text"], "Bộ Tư pháp")
            self.assertEqual(preds[1]["entities"], [])

        code = submitter.build_kaggle_gollie_script(
            {"score.py": ""},
            "",
            "",
            json.dumps(config),
            context_mode="heading_only",
            b2_base_model="Qwen/Qwen2.5-14B-Instruct",
        )
        self.assertIn("Qwen/Qwen2.5-14B-Instruct", code)
        self.assertIn("m2_vs_b2_silver_dev_comparison.json", code)
        self.assertIn("paired_bootstrap(", code)
        compile(code, "<kaggle_gollie_script>", "exec")
        submitter.main(["--kernel", "honghaco/legalner-v2-gollie", "--silver-dataset", "honghaco/silver-v2", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
