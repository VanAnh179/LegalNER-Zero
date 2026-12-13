import unittest

from legalner_zero.v2.structure_v2 import extract_clean_heading, parse_v2, segment_document_v2


class StructureV2Test(unittest.TestCase):
    def test_signature_does_not_inherit_preceding_article_heading(self):
        doc = (
            "Điều 3. Chánh Văn phòng Bộ Xây dựng chịu trách nhiệm thi hành.\n"
            "Tổ chức thực hiện từ ngày ký.\n\n"
            "KT. BỘ TRƯỞNG\n"
            "THỨ TRƯỞNG\n"
            "Nguyễn Văn A\n"
        )
        nodes = parse_v2(doc)
        self.assertEqual("".join(n.raw for n in nodes), doc)
        for n in nodes:
            self.assertEqual(n.raw, doc[n.start : n.end])
            if n.kind in ("signature", "name"):
                self.assertEqual(n.path, ())

        rows = segment_document_v2(doc, "doc1", "Bat_dong_san", "public_test")
        sig_rows = [r for r in rows if r["kind"] in ("signature", "name")]
        self.assertTrue(sig_rows)
        for r in sig_rows:
            self.assertEqual(r["heading"], "")

    def test_attached_plan_and_roman_heading_break_decision_scope(self):
        doc = (
            "Điều 3. Chánh Văn phòng Bộ chịu trách nhiệm thi hành.\n"
            "Quyết định có hiệu lực từ ngày ký.\n\n"
            "KẾ HOẠCH TRIỂN KHAI\n"
            "I. MỤC ĐÍCH VÀ YÊU CẦU\n"
            "- Đơn vị phối hợp: Vụ Pháp chế.\n"
        )
        rows = segment_document_v2(doc, "137", "Bat_dong_san", "public_test")
        plan_row = next(r for r in rows if "Vụ Pháp chế" in r["text"])
        self.assertEqual(plan_row["heading"], "I. MỤC ĐÍCH VÀ YÊU CẦU")
        self.assertNotIn("Điều 3", plan_row["heading"])

    def test_extract_clean_heading_strips_glued_body_clause(self):
        glued = "Điều 12. Trình tự thụ lý giải quyết 1. Tòa án nhân dân có thẩm quyền thụ lý ngay hồ sơ."
        self.assertEqual(extract_clean_heading(glued), "Điều 12. Trình tự thụ lý giải quyết")
        self.assertEqual(extract_clean_heading("Đoạn văn bình thường không phải tiêu đề."), "")


if __name__ == "__main__":
    unittest.main()
