from types import SimpleNamespace
import unittest

from legalner_zero.ner_context import Case, Neighbor, build_cases, edge_sentence, project_entities
from legalner_zero.run_ner_ab import check_token_budget, infer_mode


def source_row(segment_id, text, start, *, section="one", heading="Điều 1. Tên điều", split="dev", kind="body"):
    return {
        "segment_id": segment_id, "text": text, "start": start, "end": start + len(text),
        "split": split, "domain": "dev-domain", "sample_id": "doc", "kind": kind,
        "section_id": section, "heading": heading,
    }


class ContextTest(unittest.TestCase):
    def test_neighbor_uses_only_one_complete_sentence(self):
        self.assertEqual(edge_sentence("1. Tại TP. Hà Nội. Có hai ý.", first=True), "1. Tại TP. Hà Nội.")
        self.assertEqual(edge_sentence("Đã ký. Áp dụng mức 1.200 đồng.", first=False), "Áp dụng mức 1.200 đồng.")
        self.assertEqual(edge_sentence('Mở đầu. Họ viết “Xong!”', first=False), 'Họ viết “Xong!”')
        self.assertEqual(edge_sentence("Câu trước. Khoản tiếp theo:", first=False), "")
        self.assertEqual(edge_sentence("a) Nêu một trường hợp;", first=True), "")

    def test_lowercase_clause_letter_ends_a_sentence_but_initial_does_not(self):
        self.assertEqual(edge_sentence("Xem điểm a. Việc này phải làm.", first=True), "Xem điểm a.")
        self.assertEqual(edge_sentence("Mở đầu. Xem khoản b. Hết.", first=False), "Hết.")
        self.assertEqual(edge_sentence("Ông Nguyễn Văn A. đã ký. Xong.", first=True), "Ông Nguyễn Văn A. đã ký.")

    def test_full_source_neighbors_and_heading_override_keep_target_exact(self):
        heading = "Điều 1. Tên điều 1. Phần thân đã gộp."
        before = source_row("before", "Câu đầu. Câu sát bên trái.", 0, heading=heading)
        target = source_row("target", "Tiếng Việt 😀\nGiữ khoảng trắng.", 50, heading=heading)
        after = source_row("after", "Câu sát bên phải. Câu thứ hai.", 110, heading=heading)
        case, = build_cases([after, target, before], [target], {"one": len("Điều 1. Tên điều")})
        self.assertEqual(case.model_input("A"), (target["text"], 0))
        self.assertEqual(case.before, Neighbor("before", "Câu sát bên trái."))
        self.assertEqual(case.after, Neighbor("after", "Câu sát bên phải."))
        model_text, start = case.model_input("B")
        self.assertEqual(model_text[start:start + len(target["text"])], target["text"])
        self.assertNotIn("Phần thân đã gộp", model_text)

    def test_does_not_cross_section_split_or_non_text_row(self):
        before = source_row("before", "Một câu.", 0, section="other")
        target = source_row("target", "Văn bản đích.", 50)
        table = source_row("table", "Ô của bảng.", 90, kind="table_cell")
        later = source_row("later", "Xa hơn.", 130)
        other_split = source_row("test", "Khác tập.", 35, split="public_test")
        case, = build_cases([later, other_split, before, target, table], [target], {})
        self.assertIsNone(case.before)
        self.assertIsNone(case.after)
        self.assertEqual(case.model_input("B")[0], f'{target["heading"]}\n\n{target["text"]}')

    def test_preamble_is_retained_as_same_target_in_both_modes(self):
        preamble = source_row("pre", "Căn cứ Luật A.", 0, section="preamble", heading="")
        neighbor = source_row("next", "Căn cứ Luật B.", 30, section="preamble", heading="")
        case, = build_cases([preamble, neighbor], [{"segment_id": "pre"}], {})
        self.assertEqual(case.model_input("A"), case.model_input("B"))
        with self.assertRaisesRegex(ValueError, "differs from source"):
            build_cases([preamble], [{**preamble, "text": "Changed"}], {})


class ProjectionTest(unittest.TestCase):
    labels = {"law": "VAN_BAN", "agency": "CO_QUAN"}

    def test_keep_only_contained_spans_and_rebase_unicode_offsets(self):
        case = Case("x", "scope", "Luật A 😀", "Điều 1", Neighbor("p", "Luật P."), Neighbor("n", "Luật N."))
        text, base = case.model_input("B")
        stop = base + len(case.text)

        def prediction(start, end):
            return {"start": start, "end": end, "text": text[start:end], "score": 0.8, "label": "law"}

        raw = [prediction(0, 4), prediction(base - 1, base + 4), prediction(base, stop),
               prediction(stop - 1, stop + 3), prediction(stop + 2, len(text))]
        entities, rejected = project_entities(raw, text, case.text, base, self.labels)
        self.assertEqual(entities, [{"start": 0, "end": len(case.text), "text": case.text, "score": 0.8, "label": "VAN_BAN"}])
        self.assertEqual([e["reason"] for e in rejected], [
            "context_only", "crosses_target_boundary", "crosses_target_boundary", "context_only",
        ])
        with self.assertRaisesRegex(ValueError, "Invalid model prediction"):
            project_entities([{**raw[0], "text": "bad"}], text, case.text, base, self.labels)

    def test_both_modes_use_the_same_model_parameters_and_targets(self):
        case = Case("item", "s", "Luật A", "Mục I. Tên mục")
        calls = []

        def predict(texts, **kwargs):
            calls.append((texts.copy(), kwargs))
            return [[] for _ in texts]

        model = SimpleNamespace(predict=predict)
        settings = {"labels": self.labels, "threshold": 0.5}
        a, _, _ = infer_mode(model, [case], "A", settings, 4)
        b, audit, _ = infer_mode(model, [case], "B", settings, 4)
        self.assertEqual(a, b)
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(calls[0][0], [case.text])
        self.assertEqual(audit[0]["target_window"], [len(case.heading) + 2, len(case.heading) + 2 + len(case.text)])

    def test_budget_rejects_context_that_would_truncate(self):
        case = Case("item", "s", "AB", "Điều 1")
        model = SimpleNamespace(
            build_prompt=lambda labels: "labels ",
            tokenizer=lambda text, **kwargs: {"input_ids": list(text)},
            config=SimpleNamespace(max_seq_length=10),
        )
        self.assertEqual(check_token_budget(model, [case], "A", ["law"]), [9])
        with self.assertRaisesRegex(ValueError, "item in B needs"):
            check_token_budget(model, [case], "B", ["law"])


if __name__ == "__main__":
    unittest.main()
