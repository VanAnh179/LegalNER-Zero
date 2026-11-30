import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_hymt2_baseline.py"
spec = importlib.util.spec_from_file_location("extract_hymt2_baseline", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class ExtractHymt2BaselineTest(unittest.TestCase):
    def _build_fixture(self, root: Path):
        raw_doc = (
            "CHÍNH PHỦ        CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n"
            "                 -------\n"
            "                 Độc lập - Tự do - Hạnh phúc\n\n"
            "CHÍNH PHỦ\n\n"
            "Điều 1. Phạm vi\n\n"
            "1. Câu mở đầu. Căn cứ vào Luật này, Bộ Tư pháp thực hiện.\n\n"
            "- Đơn vị phối hợp: Vụ Pháp chế;\n"
            "- Thời hạn: Quý I.\n\n"
            "- Đơn vị phối hợp: Vụ Pháp chế;\n"
            "- Thời hạn: Quý II.\n\n"
            "KT. BỘ TRƯỞNG\n"
            "THỨ TRƯỞNG\n"
            "Nguyễn Văn A\n"
        )
        # Compute exact offsets in raw_doc
        def span(sub: str, start_at: int = 0) -> list[int]:
            idx = raw_doc.index(sub, start_at)
            return [idx, idx + len(sub)]

        s_cp1 = span("CHÍNH PHỦ")
        s_ch = span("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM")
        s_dl = span("Độc lập - Tự do - Hạnh phúc")
        s_cp2 = span("CHÍNH PHỦ", s_cp1[1])
        s_art = span("1. Câu mở đầu. Căn cứ vào Luật này, Bộ Tư pháp thực hiện.")
        s_dup1 = span("- Đơn vị phối hợp: Vụ Pháp chế;")
        s_dup2 = span("- Đơn vị phối hợp: Vụ Pháp chế;", s_dup1[1])
        s_kt = span("KT. BỘ TRƯỞNG")
        s_tt = span("THỨ TRƯỞNG")

        csv_path = root / "en-vi-public_test.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["sample_id", "category", "vietnamese_markdown", "english_markdown"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "sample_id": "Bat_dong_san/1",
                    "category": "Bat_dong_san",
                    "vietnamese_markdown": raw_doc,
                    "english_markdown": "REFERENCE MUST NOT BE USED",
                }
            )

        trace_records = [
            {
                "run_id": "test_run",
                "doc_id": "Bat_dong_san/1",
                "unit_id": "u0",
                "attempt": 0,
                "selected": True,
                "node_ids": ["n0", "n1", "n2"],
                "source_offsets": [s_cp1, s_ch, s_dl],
                "segments": {
                    "n0": "GOVERNMENT",
                    "n1": "SOCIALIST REPUBLIC OF VIETNAM",
                    "n2": "Independence - Freedom - Happiness",
                },
            },
            {
                "run_id": "test_run",
                "doc_id": "Bat_dong_san/1",
                "unit_id": "u1",
                "attempt": 0,
                "selected": True,
                "node_ids": ["n3", "n4"],
                "source_offsets": [s_cp2, s_art],
                "segments": {
                    "n3": "GOV",
                    "n4": "1. Opening sentence. Pursuant to this Law, the Ministry of Justice shall implement.",
                },
            },
            # Rejected attempt should be ignored
            {
                "run_id": "test_run",
                "doc_id": "Bat_dong_san/1",
                "unit_id": "u2",
                "attempt": 0,
                "selected": False,
                "node_ids": ["n5"],
                "source_offsets": [s_dup1],
                "segments": {"n5": "WRONG UNSELECTED"},
            },
            {
                "run_id": "test_run",
                "doc_id": "Bat_dong_san/1",
                "unit_id": "u2",
                "attempt": 1,
                "selected": True,
                "node_ids": ["n5", "n6", "n7", "n8"],
                "source_offsets": [s_dup1, s_dup2, s_kt, s_tt],
                "segments": {
                    "n5": "- Coordinating unit Q1: Legal Department;",
                    "n6": "- Coordinating unit Q2: Legal Department;",
                    "n7": "PP. MINISTER",
                    "n8": "VICE MINISTER",
                },
            },
        ]
        trace_path = root / "generation_trace.jsonl"
        trace_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in trace_records) + "\n",
            encoding="utf-8",
        )

        pred_en_dir = root / "pred_en"
        md_dir = pred_en_dir / "Bat_dong_san"
        md_dir.mkdir(parents=True)
        (md_dir / "1.md").write_text(
            "\n".join(
                [
                    "GOVERNMENT SOCIALIST REPUBLIC OF VIETNAM Independence - Freedom - Happiness",
                    "GOV",
                    "1. Opening sentence. Pursuant to this Law, the Ministry of Justice shall implement.",
                    "- Coordinating unit Q1: Legal Department;",
                    "- Coordinating unit Q2: Legal Department;",
                    "PP. MINISTER",
                    "VICE MINISTER",
                    "Nguyễn Văn A",
                ]
            ),
            encoding="utf-8",
        )

        targets = [
            {
                "segment_id": "Bat_dong_san/1:SEG_000000",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "section_id": "Bat_dong_san/1:preamble",
                "heading": "",
                "kind": "body",
                "start": 0,
                "end": 80,
                "text": "CHÍNH PHỦ CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM Độc lập - Tự do - Hạnh phúc",
            },
            {
                "segment_id": "Bat_dong_san/1:SEG_000002",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "section_id": "Bat_dong_san/1:preamble",
                "heading": "",
                "kind": "body",
                "start": 90,
                "end": 99,
                "text": "CHÍNH PHỦ",
            },
            {
                "segment_id": "Bat_dong_san/1:SEG_000004",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "section_id": "Bat_dong_san/1:SEG_000003",
                "heading": "Điều 1. Phạm vi",
                "kind": "body",
                "start": 120,
                "end": 162,
                "text": "Căn cứ vào Luật này, Bộ Tư pháp thực hiện.",
            },
            {
                "segment_id": "Bat_dong_san/1:SEG_000008",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "section_id": "Bat_dong_san/1:SEG_000003",
                "heading": "Điều 1. Phạm vi",
                "kind": "list",
                "start": 210,
                "end": 241,
                "text": "- Đơn vị phối hợp: Vụ Pháp chế;",
            },
            {
                "segment_id": "Bat_dong_san/1:SEG_000010",
                "sample_id": "Bat_dong_san/1",
                "domain": "Bat_dong_san",
                "section_id": "Bat_dong_san/1:SEG_000003",
                "heading": "Điều 1. Phạm vi",
                "kind": "signature",
                "start": 260,
                "end": 297,
                "text": "KT. BỘ TRƯỞNG THỨ TRƯỞNG Nguyễn Văn A",
            },
        ]
        targets_path = root / "targets.jsonl"
        targets_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in targets) + "\n",
            encoding="utf-8",
        )

        gold = [
            {"segment_id": "Bat_dong_san/1:SEG_000000", "entities": [{"start": 0, "end": 9, "label": "CO_QUAN"}]},
            {"segment_id": "Bat_dong_san/1:SEG_000002", "entities": [{"start": 0, "end": 9, "label": "CO_QUAN"}]},
            {"segment_id": "Bat_dong_san/1:SEG_000004", "entities": [{"start": 21, "end": 31, "label": "CO_QUAN"}]},
            {"segment_id": "Bat_dong_san/1:SEG_000008", "entities": [{"start": 19, "end": 30, "label": "CO_QUAN"}]},
            {"segment_id": "Bat_dong_san/1:SEG_000010", "entities": []},
        ]
        gold_path = root / "gold.jsonl"
        gold_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in gold) + "\n",
            encoding="utf-8",
        )

        pred_b = [
            {"segment_id": "Bat_dong_san/1:SEG_000000", "text": targets[0]["text"], "entities": []},
            {"segment_id": "Bat_dong_san/1:SEG_000002", "text": targets[1]["text"], "entities": []},
            {
                "segment_id": "Bat_dong_san/1:SEG_000004",
                "text": targets[2]["text"],
                "entities": [{"start": 21, "end": 31, "text": "Bộ Tư pháp", "label": "CO_QUAN", "score": 0.9}],
            },
            {"segment_id": "Bat_dong_san/1:SEG_000008", "text": targets[3]["text"], "entities": []},
            {"segment_id": "Bat_dong_san/1:SEG_000010", "text": targets[4]["text"], "entities": []},
        ]
        pred_b_path = root / "pred_b.jsonl"
        pred_b_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_b) + "\n",
            encoding="utf-8",
        )

        ctx_audit = [
            {
                "segment_id": "Bat_dong_san/1:SEG_000008",
                "before": None,
                "after": {"segment_id": "Bat_dong_san/1:SEG_000009", "text": "- Thời hạn: Quý II."},
            }
        ]
        ctx_path = root / "context_audit.jsonl"
        ctx_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ctx_audit) + "\n",
            encoding="utf-8",
        )
        return targets_path, csv_path, trace_path, pred_en_dir, gold_path, pred_b_path, ctx_path

    def test_end_to_end_extraction_and_disambiguation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            targets_p, csv_p, trace_p, md_dir, gold_p, pred_b_p, ctx_p = self._build_fixture(root)
            out_dir = root / "out"
            rc = mod.main(
                [
                    "--targets", str(targets_p),
                    "--vlsp-csv", str(csv_p),
                    "--trace", str(trace_p),
                    "--pred-en-dir", str(md_dir),
                    "--gold", str(gold_p),
                    "--pred-b", str(pred_b_p),
                    "--context-audit", str(ctx_p),
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            rows = mod.read_jsonl(out_dir / "public_test_120_hymt2_baseline.jsonl")
            self.assertEqual(len(rows), 5)

            # 1. Header multi-node ignores separator '-------'
            self.assertEqual(rows[0]["alignment_type"], "exact_multi_node")
            self.assertEqual(
                rows[0]["hy_mt2_en"],
                "GOVERNMENT SOCIALIST REPUBLIC OF VIETNAM Independence - Freedom - Happiness",
            )
            # 2. Second 'CHÍNH PHỦ' chosen (not position 0)
            self.assertEqual(rows[1]["source_node_ids"], ["n3"])
            self.assertEqual(rows[1]["hy_mt2_en"], "GOV")
            # 3. Sub-node explicitly annotated
            self.assertEqual(rows[2]["alignment_type"], "sub_of_single_node")
            self.assertIn("1. Câu mở đầu.", rows[2]["alignment_note"])
            # 4. Duplicate disambiguated to Q2 via context_audit 'after'
            self.assertEqual(rows[3]["source_node_ids"], ["n6"])
            self.assertEqual(rows[3]["hy_mt2_en"], "- Coordinating unit Q2: Legal Department;")
            # 5. Signature preserves untranslated signature_name verbatim
            self.assertEqual(rows[4]["hy_mt2_en"], "PP. MINISTER VICE MINISTER Nguyễn Văn A")

            audit = json.loads((out_dir / "extraction_audit.json").read_text(encoding="utf-8"))
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["coverage"]["with_gold_entity"], 4)
            self.assertEqual(audit["coverage"]["with_pred_b"], 1)

    def test_verify_catches_id_order_text_and_monotonic_violations(self):
        targets = [
            {"segment_id": "d/1:SEG_1", "sample_id": "d/1", "text": "A"},
            {"segment_id": "d/1:SEG_2", "sample_id": "d/1", "text": "B"},
        ]
        doc_nodes = {
            "d/1": [
                {"nid": "n0", "en_raw": "A_en"},
                {"nid": "n1", "en_raw": "B_en"},
            ]
        }
        good = [
            {
                "segment_id": "d/1:SEG_1",
                "sample_id": "d/1",
                "text": "A",
                "hy_mt2_en": "A_en",
                "source_node_ids": ["n0"],
                "source_raw_span": [0, 10],
            },
            {
                "segment_id": "d/1:SEG_2",
                "sample_id": "d/1",
                "text": "B",
                "hy_mt2_en": "B_en",
                "source_node_ids": ["n1"],
                "source_raw_span": [15, 25],
            },
        ]
        self.assertEqual(mod.verify_extraction(good, targets, doc_nodes), [])

        # Swapped raw spans -> monotonic violation
        bad_mono = [dict(good[0], source_raw_span=[20, 30]), dict(good[1], source_raw_span=[5, 10])]
        self.assertTrue(any("monotonic" in e for e in mod.verify_extraction(bad_mono, targets, doc_nodes)))

        # Modified Vietnamese text -> text violation
        bad_text = [dict(good[0], text="CHANGED"), good[1]]
        self.assertTrue(any("Vietnamese text differs" in e for e in mod.verify_extraction(bad_text, targets, doc_nodes)))

        # Wrong order -> order violation
        self.assertTrue(any("order" in e for e in mod.verify_extraction(good[::-1], targets, doc_nodes)))


if __name__ == "__main__":
    unittest.main()
