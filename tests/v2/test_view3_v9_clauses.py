"""One check per Quy-tac-gan-nhan-v9 clause that View 3 can decide, plus zero-shot purity."""

import json
from pathlib import Path
import re
import unittest

from legalner_zero.v2.guideline_schema import (
    ZERO_SHOT_GUIDELINE_SPEC,
    parse_json_entity_response,
    build_gollie_zero_shot_messages,
    build_teacher_zero_shot_messages,
    verify_zero_shot_purity,
)
from legalner_zero.v2.guideline_verifier import aggregate_triview_consensus, verify_and_calibrate_span

_ROOT = Path(__file__).resolve().parents[2]
GUIDELINE = next(
    (
        p
        for p in (
            _ROOT / "docs" / "private" / "Quy-tac-gan-nhan-v9.md",
            _ROOT / "docs" / "Quy-tac-gan-nhan-v9.md",
        )
        if p.exists()
    ),
    _ROOT / "docs" / "private" / "Quy-tac-gan-nhan-v9.md",
)
CQ, VB = "CO_QUAN", "VAN_BAN"

# (clause, sentence, raw model span, label, expected span or None when rejected). Sentences are synthetic.
CASES = [
    ("B1", "THÔNG TƯ SỬA ĐỔI, BỔ SUNG CỦA THÔNG TƯ SỐ 77/2019/TT-XYZ NGÀY 02/02/2019",
     "THÔNG TƯ SỬA ĐỔI, BỔ SUNG CỦA THÔNG TƯ SỐ 77/2019/TT-XYZ", VB, "THÔNG TƯ SỐ 77/2019/TT-XYZ"),
    ("B2", "BỘ XÂY CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM DỰNG Độc lập - Tự do",
     "BỘ XÂY CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM DỰNG", CQ, None),
    ("B2-fragment", "BỘ XÂY CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM DỰNG Độc lập - Tự do", "BỘ XÂY", CQ, None),
    ("B3", "Áp dụng Điều lệ bảo hiểm tiền gửi năm 1999.", "Điều lệ bảo hiểm tiền gửi năm 1999", VB,
     "Điều lệ bảo hiểm tiền gửi năm 1999"),
    ("B4", "Ban Thư ký của Chương trình giúp việc.", "Ban Thư ký của Chương trình", CQ, None),
    ("B5", "Kèm Danh mục thiết bị cấm nhập.", "Danh mục thiết bị cấm nhập", VB, None),
    ("B6", "Chánh Thanh tra Sở Xây dựng ký.", "Chánh Thanh tra Sở Xây dựng", CQ, "Sở Xây dựng"),
    ("B6-split", "Chánh Thanh tra Sở Xây dựng ký.", "Thanh tra Sở Xây dựng", CQ, "Sở Xây dựng"),
    ("B6-alone", "Thanh tra Sở Xây dựng kiểm tra.", "Thanh tra Sở Xây dựng", CQ, None),
    ("B7", "(sau đây viết tắt là Luật số 5/2001/QH10);", "sau đây viết tắt là Luật số 5/2001/QH10", VB,
     "Luật số 5/2001/QH10"),
    ("C1", "Trình dự thảo Luật Nhà ở.", "dự thảo Luật Nhà ở", VB, "Luật Nhà ở"),
    ("C1-unnamed", "Trình dự thảo Thông tư.", "dự thảo Thông tư", VB, None),
    ("C2", "Tòa án nhân dân đang thụ lý.", "Tòa án nhân dân đang thụ lý", CQ, "Tòa án nhân dân"),
    ("C3", "Gửi Toà án xem xét.", "Toà án", CQ, None),
    ("C3-foreign", "Gửi Tòa án nước ngoài.", "Tòa án nước ngoài", CQ, None),
    ("C4", "Giao Viện Vật liệu xây dựng.", "Viện Vật liệu xây dựng", CQ, "Viện Vật liệu xây dựng"),
    ("C5", "Vay tại Ngân hàng Chính sách xã hội huyện.", "Ngân hàng Chính sách xã hội huyện", CQ,
     "Ngân hàng Chính sách xã hội huyện"),
    ("C6", "Hội đồng Trọng tài giải quyết.", "Hội đồng Trọng tài", CQ, None),
    ("C7", "Luật sửa đổi, bổ sung một số điều của Bộ luật Dân sự, Luật Nhà ở.",
     "Luật sửa đổi, bổ sung một số điều của Bộ luật Dân sự, Luật Nhà ở", VB,
     "Luật sửa đổi, bổ sung một số điều của Bộ luật Dân sự, Luật Nhà ở"),
    ("C8", "Bộ trưởng ban hành Thông tư quy định mẫu sổ.", "Thông tư quy định mẫu sổ", VB, None),
    ("C9", "Các phòng, Chi cục Thuế thực hiện.", "Chi cục Thuế", CQ, "Chi cục Thuế"),
    ("C10", "Theo công điện số 9/CĐ-ABC ngày 1/1/2020.", "công điện số 9/CĐ-ABC", VB, None),
    ("C10-code", "Theo công điện số 9/CĐ-ABC ngày 1/1/2020.", "9/CĐ-ABC", VB, None),
    ("A1", "Công ước bảo vệ di sản thế giới (WHC) quy định.", "Công ước bảo vệ di sản thế giới (WHC)", VB,
     "Công ước bảo vệ di sản thế giới"),
    ("A4", "Quyết định của Chủ tịch huyện.", "Quyết định của Chủ tịch huyện", VB, None),
    ("CO4-lien-name", "Liên đoàn Lao động tỉnh góp ý.", "Liên đoàn Lao động tỉnh", CQ, "Liên đoàn Lao động tỉnh"),
    ("CO4-lien-bo", "Thông tư của Liên Bộ Tài chính.", "Liên Bộ Tài chính", CQ, "Bộ Tài chính"),
    ("CO4-state-title", "Trình Chủ tịch nước.", "Chủ tịch nước", CQ, None),
    ("VB3-code-of-law", "Luật sửa đổi một số điều của Bộ luật Hình sự.",
     "Luật sửa đổi một số điều của Bộ luật Hình sự", VB, "Luật sửa đổi một số điều của Bộ luật Hình sự"),
    ("VB4", "Nghị định số 3/2010/NĐ-CP của Chính phủ quy định.", "Nghị định số 3/2010/NĐ-CP của Chính phủ quy định",
     VB, "Nghị định số 3/2010/NĐ-CP"),
    ("VB5", "Theo khoản 2 Điều 6bis của Luật Đất đai.", "khoản 2 Điều 6bis của Luật Đất đai", VB, "Luật Đất đai"),
    ("VB8", "Số: 63-CP Hà Nội", "Số: 63-CP", VB, None),
    ("CO4-president-tail", "Chủ tịch nước đối với người nộp đơn.", "Chủ tịch nước đối với người nộp đơn", CQ, None),
    ("CO4-title-verb", "Bộ trưởng quy định chi tiết.", "Bộ trưởng quy định chi tiết", CQ, None),
    ("CO2-verb-tail", "Bộ Công an chủ trì thực hiện.", "Bộ Công an chủ trì thực hiện", CQ, "Bộ Công an"),
    ("VB1-number-ends", "Nghị quyết số 8/2024/QH15 khi có căn cứ.", "Nghị quyết số 8/2024/QH15 khi có căn cứ", VB,
     "Nghị quyết số 8/2024/QH15"),
    ("VB1-ampersand", "Theo Thông tư số 9/2012/TT-BLĐTB&XH ngày 2/2/2012.",
     "Thông tư số 9/2012/TT-BLĐTB&XH ngày 2/2/2012", VB, "Thông tư số 9/2012/TT-BLĐTB&XH"),
    ("VB5-list", "Theo Điều 33, 34, 35 quy định.", "Điều 33, 34, 35", VB, None),
    ("S4-this-law", "Điều 19 của Luật này dù cư trú ở đâu.", "Điều 19 của Luật này dù cư trú", VB, None),
    ("S4-this-article", "Theo khoản 2 Điều này và giấy tờ.", "khoản 2 Điều này và giấy tờ", VB, None),
    ("S4-no-number", "Theo Điều 38 của Nghị định số", "Điều 38 của Nghị định số", VB, None),
    ("S4-guidance", "Theo Luật Cư trú và các văn bản hướng dẫn.", "Luật Cư trú và các văn bản hướng dẫn", VB,
     "Luật Cư trú"),
    ("VB5-leftover", "Sửa khoản 6 như sau.", "khoản 6 như sau", VB, None),
    ("S4-other-law", "Theo luật khác.", "luật khác", VB, None),
    ("S4-each-level", "Phối hợp các cấp.", "các cấp", CQ, None),
    ("CO4-deputy-auditor", "Ý kiến Phó Tổng Kiểm toán nhà nước.", "Phó Tổng Kiểm toán nhà nước", CQ,
     "Kiểm toán nhà nước"),
    ("S1-protection-cert", "Nộp Văn bằng bảo hộ kiểu dáng công nghiệp.", "Văn bằng bảo hộ kiểu dáng công nghiệp",
     VB, None),
    # T40 follow-up: titles and generic phrases the revised teacher prompt produced.
    ("CO4-member-title", "Ủy viên Bộ Chính trị chỉ đạo.", "Ủy viên Bộ Chính trị", CQ, "Bộ Chính trị"),
    ("CO4-party-secretary", "Bí thư Trung ương Đảng chỉ đạo.", "Bí thư Trung ương Đảng", CQ, None),
    ("CO4-head-of-level", "Thủ trưởng cấp Bộ ký.", "Thủ trưởng cấp Bộ", CQ, None),
    ("S4-government-level", "Các cấp ủy, chính quyền phối hợp.", "chính quyền", CQ, None),
    ("S4-bare-type-list", "Trong các Bộ, ban, ngành, cơ quan, đơn vị.", "Bộ, ban, ngành, cơ quan, đơn vị", CQ, None),
    ("S4-function-agency", "Báo cơ quan bảo hiểm xã hội.", "cơ quan bảo hiểm xã hội", CQ, None),
    ("S4-named-function-agency", "Báo Cơ quan bảo hiểm xã hội Việt Nam.", "Cơ quan bảo hiểm xã hội Việt Nam", CQ,
     "Cơ quan bảo hiểm xã hội Việt Nam"),
    ("S1-database-not-doc", "Cập nhật Cơ sở dữ liệu quốc gia về dân cư.", "Cơ sở dữ liệu quốc gia về dân cư", VB, None),
    ("S1-database-not-agency", "Cập nhật Cơ sở dữ liệu quốc gia về dân cư.", "Cơ sở dữ liệu quốc gia về dân cư", CQ,
     None),
    ("VB2-date-left-out", "Căn cứ Luật Phá sản ngày 19 tháng 6 năm 2014;", "Luật Phá sản", VB,
     "Luật Phá sản ngày 19 tháng 6 năm 2014"),
    ("VB2-year-left-out", "Theo Bộ luật Hình sự\n  năm 2015 thì", "Bộ luật Hình sự", VB, "Bộ luật Hình sự\n  năm 2015"),
    ("VB2-no-date-after", "Theo Luật Phá sản và Luật Doanh nghiệp.", "Luật Phá sản", VB, "Luật Phá sản"),
    ("VB1-code-drops-date", "Căn cứ Nghị định số 5/2020/NĐ-CP ngày 01/01/2020;", "Nghị định số 5/2020/NĐ-CP", VB,
     "Nghị định số 5/2020/NĐ-CP"),
    ("S1-form-not-doc", "Nộp Giấy đề nghị đăng ký tập sự hành nghề công chứng.",
     "Giấy đề nghị đăng ký tập sự hành nghề công chứng", VB, None),
    ("S1-template-not-doc", "Theo Mẫu số 58 Phụ lục V.", "Mẫu số 58 Phụ lục V", VB, None),
    ("S4-unnumbered-decision", "Ban hành Quyết định đặc xá.", "Quyết định đặc xá", VB, None),
    ("VB1-old-style-code", "Theo Quyết định số 595-TTg về việc.", "Quyết định số 595-TTg", VB, "Quyết định số 595-TTg"),
    ("S4-unnumbered-decision-lower", "Ra quyết định áp dụng biện pháp hành chính.",
     "quyết định áp dụng biện pháp hành chính", VB, None),
    ("S4-common-noun-agency", "Chuyển đến bệnh viện gần nhất.", "bệnh viện", CQ, None),
    ("S4-lowercase-system-name", "Báo ủy ban nhân dân cấp tỉnh.", "ủy ban nhân dân cấp tỉnh", CQ,
     "ủy ban nhân dân cấp tỉnh"),
    ("S4-mission-kind", "Gửi Cơ quan đại diện Việt Nam ở nước ngoài.", "Cơ quan đại diện Việt Nam ở nước ngoài", CQ,
     None),
    ("S4-sector-inspectorate", "Thanh tra chuyên ngành kiểm tra.", "Thanh tra chuyên ngành", CQ, None),
    ("S4-named-inspectorate", "Thanh tra Chính phủ kiểm tra.", "Thanh tra Chính phủ", CQ, "Thanh tra Chính phủ"),
]


class View3ClauseTest(unittest.TestCase):
    def test_every_clause(self):
        for clause, sentence, raw, label, expected in CASES:
            with self.subTest(clause=clause):
                start = sentence.index(raw)
                verdict = verify_and_calibrate_span(sentence, start, start + len(raw), label)
                self.assertEqual(verdict.get("span", {}).get("text"), expected)

    def test_consensus_drops_agency_nested_in_document_name(self):
        text = "Theo Luật Tổ chức Chính phủ."
        run = [
            {"start": 5, "end": len(text) - 1, "label": VB},
            {"start": text.index("Chính phủ"), "end": len(text) - 1, "label": CQ},
        ]
        result = aggregate_triview_consensus(text, "", [run, run, run])
        self.assertEqual([e["label"] for e in result["entities"]], [VB])
        self.assertIn("nested_in_document", [n["negative_type"] for n in result["hard_negatives"]])


class SpanAlignmentTest(unittest.TestCase):
    @staticmethod
    def _parse(text: str, spans: list[tuple[str, str]]) -> list[tuple[str, int]]:
        raw = json.dumps({"entities": [{"text": t, "label": lab} for t, lab in spans]}, ensure_ascii=False)
        return [(e["text"], e["start"]) for e in parse_json_entity_response(raw, text)]

    def test_extraction_spacing_in_source_text(self):
        text = "Đề nghị Bộ trưởng Bộ Tư   pháp miễn nhiệm."
        self.assertEqual(self._parse(text, [("Bộ Tư pháp", CQ)]), [("Bộ Tư   pháp", 18)])

    def test_every_mention_of_a_returned_name_is_tagged(self):
        text = "Bộ Công an, Bộ trưởng Bộ Công an xem xét."
        self.assertEqual(self._parse(text, [("Bộ Công an", CQ)]), [("Bộ Công an", 0), ("Bộ Công an", 22)])

    def test_repeat_skips_law_titles_and_longer_names(self):
        text = "Căn cứ Luật Tổ chức Chính phủ; Bộ Tư pháp Hoa Kỳ; theo đề nghị của Chính phủ và Bộ Tư pháp."
        found = self._parse(text, [("Chính phủ", CQ), ("Bộ Tư pháp", CQ)])
        self.assertEqual(found, [("Chính phủ", text.rindex("Chính phủ")), ("Bộ Tư pháp", text.rindex("Bộ Tư pháp"))])

    def test_lowercase_accented_next_word_does_not_extend_a_name(self):
        # "đã", "ở", "để" start with lowercase letters that a character range like "À-Ỹ" also covers.
        text = "Bộ luật tố tụng dân sự đã được sửa đổi theo Luật sửa đổi của Bộ luật\n  tố tụng dân sự hay không."
        found = self._parse(text, [("Bộ luật\n  tố tụng dân sự", VB)])
        self.assertEqual(found, [("Bộ luật tố tụng dân sự", 0), ("Bộ luật\n  tố tụng dân sự", text.rindex("Bộ luật"))])
        text = "Gửi Bộ Tư pháp để xem xét; Bộ Tư pháp ở Hà Nội."
        self.assertEqual(self._parse(text, [("Bộ Tư pháp", CQ)]), [("Bộ Tư pháp", 4), ("Bộ Tư pháp", 27)])


class ZeroShotPurityTest(unittest.TestCase):
    def test_document_text_may_contain_marker_words(self):
        for builder in (build_teacher_zero_shot_messages, build_gollie_zero_shot_messages):
            builder("Ví dụ: mức phạt là [1,2) lần → Example: theo Bat_dong_san.", "Điều 3. Ví dụ tính thuế")

    def test_demonstrations_are_rejected(self):
        bad = (
            [{"role": "system", "content": "Bộ Y tế → CO_QUAN"}],
            [{"role": "system", "content": "CO_QUAN [0,8) Bộ Y tế"}],
            [{"role": "user", "content": "Ví dụ: Bộ Y tế"}],
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "{}"}, {"role": "user", "content": "b"}],
        )
        for messages in bad:
            with self.subTest(messages=messages), self.assertRaisesRegex(ValueError, "Zero-shot purity violation"):
                verify_zero_shot_purity(messages)

    @unittest.skipUnless(GUIDELINE.is_file(), "docs/Quy-tac-gan-nhan-v9.md không nằm trong Git")
    def test_no_guideline_example_sentence_is_in_the_prompts(self):
        section = GUIDELINE.read_text(encoding="utf-8-sig").split("## **5.")[1].split("## **6.")[0]
        # First table column holds the example sentences: "`id` · sentence" or "`sentence`".
        sentences = []
        for line in section.splitlines():
            if line.startswith("|"):
                cell = line.split("|")[1].strip()
                cell = cell.split(" · ", 1)[-1] if " · " in cell else " ".join(re.findall(r"`([^`]+)`", cell)[:1])
                sentences += [part.strip(" .…") for part in cell.split("…") if len(part.strip(" .…")) >= 25]
        self.assertGreaterEqual(len(sentences), 20)
        prompts = "\n".join(
            m["content"]
            for builder in (build_teacher_zero_shot_messages, build_gollie_zero_shot_messages)
            for m in builder("x")
        )
        spec = " ".join(v for label in ZERO_SHOT_GUIDELINE_SPEC.values() for v in label.values())
        for sentence in sentences:
            self.assertNotIn(sentence, prompts + spec)


if __name__ == "__main__":
    unittest.main()
