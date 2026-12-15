import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from legalner_zero.v2.gliner_training import (
    build_gliner_training_dataset,
    build_gliner_training_record,
    build_silver_mono_from_raw_runs,
    char_span_to_token_span,
    tokenize_with_offsets,
    tune_per_label_thresholds,
    verify_not_human_eval_split,
)


ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class GLiNERTrainingTest(unittest.TestCase):
    def test_build_silver_mono_strips_view2_weights_and_hard_negatives(self):
        cands = [
            {
                "segment_id": "d1:S1",
                "sample_id": "d1",
                "domain": "Quyen_dan_su",
                "section_id": "d1:SEC1",
                "heading": "Điều 1. Quy định",
                "text": "Theo đề nghị của Bộ trưởng Bộ Tài chính và Thông tư số 12/2021/TT-BTC.",
            }
        ]
        raw_runs = [
            {
                "split": "train",
                "segment_id": "d1:S1",
                "raw_text": [
                    '{"entities": [{"text": "Bộ trưởng Bộ Tài chính", "label": "CO_QUAN"}, {"text": "Thông tư số 12/2021/TT-BTC", "label": "VAN_BAN"}]}',
                    '{"entities": [{"text": "Bộ Tài chính", "label": "CO_QUAN"}, {"text": "Thông tư số 12/2021/TT-BTC", "label": "VAN_BAN"}]}',
                    '{"entities": [{"text": "Bộ Tài chính", "label": "CO_QUAN"}]}',
                ],
            }
        ]
        mono_rows, stats = build_silver_mono_from_raw_runs(cands, raw_runs, split="train", min_votes=2)
        self.assertEqual(len(mono_rows), 1)
        self.assertEqual(mono_rows[0]["hard_negatives"], [])
        self.assertEqual(stats["entities_by_label"], {"CO_QUAN": 1, "VAN_BAN": 1})
        self.assertEqual(stats["gpu_seconds"], 0.0)
        for ent in mono_rows[0]["entities"]:
            self.assertEqual(ent["sample_weight"], 1.0)
            self.assertEqual(ent["consensus_tier"], "mono")
            self.assertFalse(ent["bilingual_matched"])

    def test_token_alignment_weights_and_hard_negative_collision_guard(self):
        text = "Theo đề nghị của Bộ trưởng Bộ Tài chính và Nghị định số 100/2015/NĐ-CP."
        tokens, offsets = tokenize_with_offsets(text)
        s_cq = text.index("Bộ Tài chính")
        e_cq = s_cq + len("Bộ Tài chính")
        tok_span = char_span_to_token_span(s_cq, e_cq, offsets)
        self.assertIsNotNone(tok_span)
        assert tok_span is not None
        self.assertEqual(" ".join(tokens[tok_span[0] : tok_span[1] + 1]), "Bộ Tài chính")

        row = {
            "segment_id": "d1:S1",
            "sample_id": "d1",
            "domain": "Quyen_dan_su",
            "text": text,
            "entities": [
                {"start": s_cq, "end": e_cq, "text": "Bộ Tài chính", "label": "CO_QUAN", "consensus_tier": "medium"},
                {
                    "start": text.index("Nghị định"),
                    "end": text.index("."),
                    "text": "Nghị định số 100/2015/NĐ-CP",
                    "label": "VAN_BAN",
                    "consensus_tier": "high",
                },
            ],
            "hard_negatives": [
                {
                    "start": text.index("Bộ trưởng"),
                    "end": e_cq,
                    "text": "Bộ trưởng Bộ Tài chính",
                    "label": "CO_QUAN",
                    "negative_type": "boundary_overshoot",
                },
                # Collision with positive span must be ignored as a hard negative.
                {
                    "start": s_cq,
                    "end": e_cq,
                    "text": "Bộ Tài chính",
                    "label": "CO_QUAN",
                    "negative_type": "duplicate_test",
                },
            ],
        }

        rec_mono = build_gliner_training_record(row, mode="mono")
        self.assertEqual(rec_mono["span_weights"], [1.0, 1.0])
        self.assertEqual(rec_mono["hard_negatives"], [])

        rec_biling = build_gliner_training_record(row, mode="biling", high_weight=1.0, medium_weight=0.5)
        self.assertEqual(rec_biling["span_weights"], [0.5, 1.0])
        self.assertEqual(rec_biling["hard_negatives"], [])

        rec_full = build_gliner_training_record(
            row, mode="full", high_weight=1.0, medium_weight=0.5, van_ban_weight=2.0, hard_neg_weight=1.5
        )
        self.assertEqual(rec_full["span_weights"], [0.5, 2.0])
        self.assertEqual(len(rec_full["hard_negatives"]), 1)
        self.assertEqual(rec_full["hard_negatives"][0]["negative_type"], "boundary_overshoot")

    def test_van_ban_oversampling_and_threshold_tuning(self):
        rows = [
            {
                "segment_id": "d1:S1",
                "text": "Bộ Tư pháp hướng dẫn.",
                "entities": [{"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": "CO_QUAN", "consensus_tier": "high"}],
                "hard_negatives": [],
            },
            {
                "segment_id": "d2:S1",
                "text": "Áp dụng Luật Đất đai.",
                "entities": [{"start": 8, "end": 20, "text": "Luật Đất đai", "label": "VAN_BAN", "consensus_tier": "high"}],
                "hard_negatives": [],
            },
        ]
        recs, stats = build_gliner_training_dataset(rows, mode="full", van_ban_oversample=3)
        self.assertEqual(len(recs), 4)
        self.assertEqual(stats["van_ban_oversampled_added"], 2)
        self.assertEqual(stats["entities_after_balance"]["VAN_BAN"], 3)

        gold = {
            "s1": {(0, 10, "CO_QUAN")},
            "s2": {(0, 12, "VAN_BAN")},
        }
        preds = {
            "s1": [
                {"start": 0, "end": 10, "label": "CO_QUAN", "score": 0.72},
                {"start": 15, "end": 20, "label": "CO_QUAN", "score": 0.55},
            ],
            "s2": [{"start": 0, "end": 12, "label": "VAN_BAN", "score": 0.36}],
        }
        tuned = tune_per_label_thresholds(gold, preds, threshold_grid=(0.35, 0.50, 0.65, 0.70))
        self.assertGreaterEqual(tuned["thresholds"]["CO_QUAN"], 0.65)
        self.assertEqual(tuned["thresholds"]["VAN_BAN"], 0.35)
        self.assertEqual(tuned["micro"]["f1"], 1.0)

    def test_zero_shot_guard_and_script_dry_runs(self):
        with self.assertRaisesRegex(ValueError, "Zero-shot purity violation"):
            verify_not_human_eval_split(Path("data/annotations/dev_sample_40.jsonl"), [])

        trainer = _load_script("scripts/v2/train_gliner_v2.py", "train_gliner_v2")
        submitter = _load_script("scripts/v2/submit_kaggle_v2_train_gliner.py", "submit_kaggle_v2_train_gliner")
        config = json.loads((ROOT / "configs/v2/train_gliner_v2.json").read_text(encoding="utf-8"))
        sample_rows = [
            {
                "segment_id": "d1:S1",
                "sample_id": "d1",
                "domain": "Quyen_dan_su",
                "text": "Bộ Tư pháp thực hiện Luật Đất đai.",
                "entities": [
                    {"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": "CO_QUAN", "consensus_tier": "high"},
                    {"start": 21, "end": 33, "text": "Luật Đất đai", "label": "VAN_BAN", "consensus_tier": "high"},
                ],
                "hard_negatives": [],
            }
        ]
        with TemporaryDirectory() as tmp:
            summary = trainer.train_gliner(sample_rows, sample_rows, config, Path(tmp) / "out", mode="full", dry_run=True)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["backbone"], "urchade/gliner_multi-v2.1")

        # Verify isolated protobuf>=7 venv bootstrap is embedded in Kaggle script.
        code = submitter.build_kaggle_gliner_script(
            {"score.py": ""},
            "",
            json.dumps(config),
            mode="full",
            context_mode="no_context",
            train_filename="silver_train.jsonl",
        )
        self.assertIn("protobuf>=7.0,<8", code)
        self.assertIn(".venv_gliner_pb7", code)
        submitter.main(["--kernel", "honghaco/legalner-v2-gliner", "--silver-dataset", "honghaco/silver-v2", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
