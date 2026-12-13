import unittest

from legalner_zero.v2.selective_context import (
    CONTEXT_MODES,
    build_context_input,
    merge_selective_predictions,
    needs_context_trigger,
)


class SelectiveContextTest(unittest.TestCase):
    def test_build_context_input_all_ablation_modes(self):
        text = "Đoạn đích."
        heading = "Điều 1. Quy định"
        before = "Câu trước."
        after = "Câu sau."

        self.assertEqual(build_context_input(text, heading, before, after, "no_context"), (text, 0))

        h_in, h_off = build_context_input(text, heading, before, after, "heading_only")
        self.assertEqual(h_in[h_off : h_off + len(text)], text)
        self.assertIn(heading, h_in)
        self.assertNotIn(before, h_in)
        self.assertNotIn(after, h_in)

        n_in, n_off = build_context_input(text, heading, before, after, "neighbors_only")
        self.assertEqual(n_in[n_off : n_off + len(text)], text)
        self.assertNotIn(heading, n_in)
        self.assertIn(before, n_in)
        self.assertIn(after, n_in)

        for mode in CONTEXT_MODES:
            built, off = build_context_input(text, heading, before, after, mode)
            self.assertEqual(built[off : off + len(text)], text)

    def test_needs_context_trigger_acronyms_uncertainty_and_anaphora(self):
        triggered, reasons = needs_context_trigger("UBND cấp tỉnh ban hành văn bản.")
        self.assertTrue(triggered)
        self.assertIn("legal_acronym", reasons)

        trig_roman, _ = needs_context_trigger("Theo Mục IV về đất đai.")
        self.assertFalse(trig_roman)

        trig_uncertain, reasons_u = needs_context_trigger(
            "Tòa án nhân dân giải quyết.",
            base_predictions=[{"start": 0, "end": 16, "score": 0.54, "label": "CO_QUAN"}],
        )
        self.assertTrue(trig_uncertain)
        self.assertIn("uncertain_span", reasons_u)

        trig_ana, reasons_a = needs_context_trigger("Đơn vị phối hợp: Vụ Pháp chế.")
        self.assertTrue(trig_ana)
        self.assertIn("bare_or_anaphoric_mention", reasons_a)

    def test_merge_selective_predictions_prevents_attention_hijacking(self):
        base_preds = [
            {"start": 18, "end": 29, "text": "Vụ Pháp chế", "score": 0.86, "label": "CO_QUAN"},
            {"start": 0, "end": 10, "text": "cơ quan", "score": 0.51, "label": "CO_QUAN"},
        ]
        ctx_preds = [
            {"start": 40, "end": 55, "text": "Nghị định số 1", "score": 0.91, "label": "VAN_BAN"},
        ]
        merged = merge_selective_predictions(base_preds, ctx_preds)
        texts = [m["text"] for m in merged]
        self.assertIn("Vụ Pháp chế", texts)
        self.assertIn("Nghị định số 1", texts)
        self.assertNotIn("cơ quan", texts)


if __name__ == "__main__":
    unittest.main()
