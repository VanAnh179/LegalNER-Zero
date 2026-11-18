import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from legalner_zero.prepare_vlsp import Document, prepare, segment_rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["sample_id", "category", "vietnamese_markdown", "english_markdown"])
        writer.writerows((*row, "reference") for row in rows)


class PrepareVLSPTest(unittest.TestCase):
    def test_segments_keep_offsets_and_distinguish_repeated_headings(self):
        text = "Mục IV. Quản lý\r\n  Văn bản thứ nhất. \r\n\r\n**Điều 1. Hồ sơ**\r\n  Văn bản thứ hai. \r\n\r\nĐiều 1. Hồ sơ\r\nVăn bản thứ ba."
        rows = list(segment_rows(Document("doc-01", "Bat_dong_san", text), "public_test"))

        self.assertEqual([row["text"] for row in rows], [
            "Văn bản thứ nhất.", "Văn bản thứ hai.", "Văn bản thứ ba.",
        ])
        self.assertEqual([row["heading"] for row in rows], [
            "Mục IV. Quản lý", "**Điều 1. Hồ sơ**", "Điều 1. Hồ sơ",
        ])
        self.assertEqual(len({row["section_id"] for row in rows}), 3)
        for row in rows:
            self.assertEqual(text[row["start"]:row["end"]], row["text"])

    def test_prepares_only_selected_domains_and_keeps_public_copy_of_duplicate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            train, public, output = (root / name for name in ("train.csv", "public.csv", "segments.jsonl"))
            write_csv(train, [
                ("train/1", "So_huu_tri_tue", "Nhãn hiệu A được đăng ký."),
                ("train/2", "So_huu_tri_tue", " Người nộp hồ sơ. "),
                ("train/3", "Bat_dong_san", "Tài liệu khác."),
            ])
            write_csv(public, [
                ("public/1", "Bat_dong_san", "Người nộp hồ sơ."),
                ("public/2", "Thu_tuc_to_tung", "Toà án nhận hồ sơ."),
                ("public/3", "So_huu_tri_tue", "Nhãn hiệu B được đăng ký."),
            ])

            prepare(train, public, output)
            rows = [json.loads(row) for row in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(
            [(row["split"], row["sample_id"]) for row in rows],
            [("dev", "train/1"), ("public_test", "public/1"), ("public_test", "public/2")],
        )
