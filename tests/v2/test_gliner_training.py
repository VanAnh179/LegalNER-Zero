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
    get_label_maps,
    resolve_batch_span_weights,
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
        self.assertIn("gliner==0.2.30", code)
        self.assertIn(".venv_gliner_pb7", code)
        submitter.main(["--kernel", "honghaco/legalner-v2-gliner", "--silver-dataset", "honghaco/silver-v2", "--dry-run"])

    def test_per_span_weights_no_batch_spillover_and_exact_id_to_classes_alignment(self):
        label_to_text, _ = get_label_maps("en_desc")
        cq_txt = label_to_text["CO_QUAN"]
        vb_txt = label_to_text["VAN_BAN"]

        text0 = "Theo đề nghị của Bộ trưởng Bộ Tài chính và Nghị định số 100/2015/NĐ-CP."
        text1 = "Bộ Tư pháp thực hiện Luật Đất đai."
        row0 = {
            "segment_id": "d1:S1",
            "text": text0,
            "entities": [
                {
                    "start": text0.index("Bộ Tài chính"),
                    "end": text0.index("Bộ Tài chính") + len("Bộ Tài chính"),
                    "text": "Bộ Tài chính",
                    "label": "CO_QUAN",
                    "consensus_tier": "medium",
                },
                {
                    "start": text0.index("Nghị định"),
                    "end": text0.index("."),
                    "text": "Nghị định số 100/2015/NĐ-CP",
                    "label": "VAN_BAN",
                    "consensus_tier": "high",
                },
            ],
            "hard_negatives": [
                {
                    "start": text0.index("Bộ trưởng"),
                    "end": text0.index("Bộ Tài chính") + len("Bộ Tài chính"),
                    "text": "Bộ trưởng Bộ Tài chính",
                    "label": "CO_QUAN",
                    "negative_type": "boundary_overshoot",
                }
            ],
        }
        row1 = {
            "segment_id": "d2:S1",
            "text": text1,
            "entities": [
                {
                    "start": 0,
                    "end": len("Bộ Tư pháp"),
                    "text": "Bộ Tư pháp",
                    "label": "CO_QUAN",
                    "consensus_tier": "high",
                }
            ],
            "hard_negatives": [
                {
                    "start": text1.index("Luật Đất đai"),
                    "end": text1.index("Luật Đất đai") + len("Luật Đất đai"),
                    "text": "Luật Đất đai",
                    "label": "VAN_BAN",
                    "negative_type": "generic_or_self_doc",
                }
            ],
        }
        rec0 = build_gliner_training_record(row0, mode="full", high_weight=1.0, medium_weight=0.5, van_ban_weight=2.0)
        rec1 = build_gliner_training_record(row1, mode="full", high_weight=1.0, medium_weight=0.5, van_ban_weight=2.0)

        # Deliberately swap id_to_classes on sample 1 to prove label indexing follows collator id_to_classes,
        # never a hardcoded 0/1 order.
        id_to_classes = [
            {1: cq_txt, 2: vb_txt},
            {1: vb_txt, 2: cq_txt},
        ]
        pos_updates, hn_updates = resolve_batch_span_weights(
            [rec0, rec1],
            id_to_classes,
            max_len=32,
            max_width=12,
            num_classes=2,
            hard_neg_weight=1.5,
        )

        # Sample 0: medium CO_QUAN gets exact 0.5 at cls_idx=0; high VAN_BAN gets exact 2.0 at cls_idx=1.
        # Sample 1: high CO_QUAN gets exact 1.0 at cls_idx=1 (swapped!), unaffected by VAN_BAN x2.0 or medium 0.5.
        pos_by_sample_and_cls = {(b, cls_idx): w for b, _ts, _w, cls_idx, w in pos_updates}
        self.assertEqual(pos_by_sample_and_cls[(0, 0)], 0.5)
        self.assertEqual(pos_by_sample_and_cls[(0, 1)], 2.0)
        self.assertEqual(pos_by_sample_and_cls[(1, 1)], 1.0)

        # Hard negatives map to the exact collator class index: sample 0 CO_QUAN -> 0, sample 1 VAN_BAN -> 0 (swapped!).
        hn_by_sample = {b: (cls_idx, w) for b, _ts, _w, cls_idx, w in hn_updates}
        self.assertEqual(hn_by_sample[0], (0, 2.5))
        self.assertEqual(hn_by_sample[1], (0, 2.5))

    def test_gliner_collator_helper_and_single_forward_pass_contract(self):
        trainer = _load_script("scripts/v2/train_gliner_v2.py", "train_gliner_v2")
        src = (ROOT / "scripts/v2/train_gliner_v2.py").read_text(encoding="utf-8")
        # Must never hard-import removed gliner.data_processing.collator.DataCollator or call model.model(**...).
        self.assertNotIn("from gliner.data_processing.collator import DataCollator", src)
        self.assertNotIn("model.model(", src)

        captured: dict = {}

        class FakeSpanCollator:
            def __init__(self, config, *, data_processor, return_id_to_classes=False, prepare_labels=False):
                captured["init"] = {
                    "config": config,
                    "data_processor": data_processor,
                    "return_id_to_classes": return_id_to_classes,
                    "prepare_labels": prepare_labels,
                }

            def __call__(self, batch, entity_types=None):
                captured["call_batch"] = batch
                captured["entity_types"] = entity_types
                return {"id_to_classes": [{1: t[0], 2: t[1]} for t in entity_types]}

        class FakeModel:
            config = {"max_width": 12}
            data_processor = object()
            data_collator_class = FakeSpanCollator

        collator = trainer._create_gliner_collator(FakeModel())
        self.assertTrue(captured["init"]["return_id_to_classes"])
        self.assertTrue(captured["init"]["prepare_labels"])

        labels = ["government agency or official organization", "Vietnamese legal document citation or treaty name"]
        out = trainer._collate_gliner_batch(
            collator,
            [{"tokenized_text": ["Bộ", "Tư", "pháp"], "ner": []}],
            labels,
        )
        self.assertEqual(captured["call_batch"][0]["ner_labels"], labels)
        self.assertEqual(captured["entity_types"], [labels])
        self.assertEqual(out["id_to_classes"], [{1: labels[0], 2: labels[1]}])

    def test_augment_rows_with_lowercase_preserves_offsets_and_ratio(self):
        from legalner_zero.v2.gliner_training import augment_rows_with_lowercase

        rows = [
            {
                "segment_id": f"d{i}:S1",
                "heading": "Điều 1. Quy định",
                "text": "Bộ Tư pháp hướng dẫn thi hành Luật Đất đai.",
                "entities": [{"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": "CO_QUAN", "consensus_tier": "high"}],
                "hard_negatives": [],
            }
            for i in range(8)
        ] + [
            {
                "segment_id": f"e{i}:S1",
                "heading": "",
                "text": "Quy định chung áp dụng thống nhất.",
                "entities": [],
                "hard_negatives": [],
            }
            for i in range(8)
        ]
        aug, stats = augment_rows_with_lowercase(rows, ratio=0.25, seed=20261213)
        self.assertEqual(len(aug), 20)
        self.assertEqual(stats["lowercase_added"], 4)
        self.assertEqual(stats["lowercase_added_positive"], 2)
        self.assertEqual(stats["lowercase_added_empty"], 2)
        low_rows = [r for r in aug if r.get("is_lowercase_aug")]
        for r in low_rows:
            self.assertEqual(r["text"], r["text"].lower())
            for e in r["entities"]:
                self.assertEqual(r["text"][e["start"] : e["end"]], e["text"])


if __name__ == "__main__":
    unittest.main()
