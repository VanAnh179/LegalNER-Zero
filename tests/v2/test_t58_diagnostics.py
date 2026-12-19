import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v2" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class T58DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load("run_t58_diagnostics")

    def test_m3_surgical_keeps_m1_and_only_grafts_gt12_m2_spans(self):
        long_law = "Pháp lệnh sửa đổi, bổ sung một số điều của Pháp lệnh Xử lý vi phạm hành chính ngày 02 tháng 4 năm 2008"
        text_long = f"Căn cứ {long_law} và Bộ Tư pháp."
        text_short = "Bộ Tư pháp hướng dẫn thi hành Luật Đất đai."
        m1_rows = [
            {
                "segment_id": "s_long",
                "text": text_long,
                "entities": [
                    # Partial short overlap from M1 should be replaced by the >12-token M2 span.
                    {"start": text_long.index("Pháp lệnh Xử lý"), "end": text_long.index(" ngày 02"), "text": "Pháp lệnh Xử lý vi phạm hành chính", "label": "VAN_BAN"},
                    {"start": text_long.index("Bộ Tư pháp"), "end": text_long.index("Bộ Tư pháp") + len("Bộ Tư pháp"), "text": "Bộ Tư pháp", "label": "CO_QUAN"},
                ],
            },
            {
                "segment_id": "s_short",
                "text": text_short,
                "entities": [{"start": 0, "end": 10, "text": "Bộ Tư pháp", "label": "CO_QUAN"}],
            },
        ]
        m2_rows = [
            {
                "segment_id": "s_long",
                "text": text_long,
                "entities": [
                    {"start": text_long.index(long_law), "end": text_long.index(long_law) + len(long_law), "text": long_law, "label": "VAN_BAN"},
                ],
            },
            {
                "segment_id": "s_short",
                "text": text_short,
                "entities": [],  # M2 missed everything on s_short; M3-surgical must keep M1 intact!
            },
        ]
        out, stats = self.mod.build_m3_surgical_rows(m1_rows, m2_rows, min_tokens_for_m2=13)
        self.assertEqual(stats["modified_segments"], 1)
        self.assertEqual(stats["grafted_m2_gt12_spans"], 1)
        self.assertEqual(stats["replaced_overlapping_m1_spans"], 1)
        self.assertEqual([e["text"] for e in out[0]["entities"]], [long_law, "Bộ Tư pháp"])
        self.assertEqual([e["text"] for e in out[1]["entities"]], ["Bộ Tư pháp"])

    def test_english_k0_prompt_passes_zero_shot_purity(self):
        msgs = self.mod.build_gollie_zero_shot_messages_en("Under Article 8 of the European Convention on Human Rights.")
        self.assertEqual(len(msgs), 2)
        self.assertIn("VAN_BAN", msgs[0]["content"])
        self.assertIn("K=0", msgs[0]["content"])

    def test_literal_en_gollie_prompt_preserves_exact_schema_and_tags(self):
        from legalner_zero.v2.guideline_schema import build_gollie_zero_shot_messages
        txt = "Under Article 8 of the European Convention on Human Rights."
        vi_msgs = build_gollie_zero_shot_messages(txt, prompt_lang="vi")
        en_msgs = build_gollie_zero_shot_messages(txt, prompt_lang="en_literal")
        self.assertEqual(vi_msgs[1]["content"], en_msgs[1]["content"])
        self.assertIn("class CO_QUAN(Entity):", en_msgs[0]["content"])
        self.assertIn("class VAN_BAN(Entity):", en_msgs[0]["content"])
        self.assertIn("<TARGET_TEXT>", en_msgs[1]["content"])


if __name__ == "__main__":
    unittest.main()
