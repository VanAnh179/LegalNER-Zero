"""Unit tests for Stage 3 v2 EA-MT pipeline (MT-1..MT-4), Cổng v2, MBR 1x9, and Kaggle submitter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from legalner_zero.hymt2_demo import GlossaryEntry, build_glossary_index
from legalner_zero.v2.eamt_eval import TermMemory, evaluate as evaluate_eamt, prepare_records
from legalner_zero.v2.eamt_pipeline import (
    DocumentEntityMemory,
    apply_gate_and_select,
    build_v2_glossary_index,
    filter_entities_for_hints_v2,
    has_short_repetition_loop,
    is_hint_satisfied_v2,
    plan_segment_for_config,
    select_entity_aware_mbr,
    sentence_chrf,
    validate_retranslation_v2,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v2" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class EAMTPipelineV2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.glossary_v1 = build_glossary_index(
            [
                GlossaryEntry(vi="Bộ Xây dựng", en="Ministry of Construction"),
                GlossaryEntry(vi="Chính phủ", en="Government"),
            ]
        )
        self.glossary_v2 = build_v2_glossary_index(
            [
                {"vi": "Bộ Xây dựng", "en": "Ministry of Construction", "label": "CO_QUAN", "frequency": 20, "preferred": True},
                {"vi": "Ủy ban nhân dân cấp tỉnh", "en": "Provincial People's Committee", "label": "CO_QUAN", "frequency": 31, "preferred": True},
                {"vi": "Ủy ban nhân dân cấp tỉnh", "en": "People's Committee of Province", "label": "CO_QUAN", "frequency": 5, "preferred": False},
                {"vi": "Chính phủ", "en": "Government", "label": "CO_QUAN", "frequency": 36, "preferred": True},
                {"vi": "Bộ luật Dân sự", "en": "Civil Code", "label": "VAN_BAN", "frequency": 15, "preferred": True},
            ]
        )
        self.doc_memory = DocumentEntityMemory(
            [
                {
                    "doc_id": "Bat_dong_san/137",
                    "canonical_vi": "Ủy ban nhân dân cấp tỉnh",
                    "label": "CO_QUAN",
                    "locked_en": "Provincial People's Committee",
                    "match_source": "glossary_exact",
                    "count": 4,
                    "variants": ["Ủy ban nhân dân cấp tỉnh", "ubnd cấp tỉnh"],
                    "linked_acronyms": ["UBND"],
                }
            ]
        )

    def test_v2_filter_enables_van_ban_on_all_domains_and_expands_acronyms(self) -> None:
        src = "Theo Bộ luật Dân sự và Chỉ thị 11/CT-TTg, ubnd cấp tỉnh báo cáo Thủ tướng Chính phủ."
        ents = [
            {"start": 5, "end": 19, "text": "Bộ luật Dân sự", "label": "VAN_BAN"},
            {"start": 23, "end": 40, "text": "Chỉ thị 11/CT-TTg", "label": "VAN_BAN"},
            {"start": 42, "end": 55, "text": "ubnd cấp tỉnh", "label": "CO_QUAN"},
            {"start": 65, "end": 84, "text": "Thủ tướng Chính phủ", "label": "CO_QUAN"},
        ]
        hints, decisions = filter_entities_for_hints_v2(
            source_text=src,
            entities=ents,
            glossary_v2=self.glossary_v2,
        )
        emitted_pairs = {(h["label"], h["en"]) for h in hints}
        self.assertIn(("VAN_BAN", "Civil Code"), emitted_pairs)
        self.assertIn(("VAN_BAN", "11/CT-TTg"), emitted_pairs)
        self.assertIn(("CO_QUAN", "Provincial People's Committee"), emitted_pairs)
        # Prime Minister guard must block Chính phủ -> Government
        self.assertNotIn(("CO_QUAN", "Government"), emitted_pairs)
        self.assertTrue(any(d["reason"] == "prime_minister_guard" for d in decisions))

    def test_v2_minister_context_recognizes_minister_of_x_when_ner_v2_stripped_title(self) -> None:
        src = "BỘ TRƯỞNG BỘ XÂY DỰNG ban hành kế hoạch."
        ents = [{"start": 10, "end": 21, "text": "BỘ XÂY DỰNG", "label": "CO_QUAN"}]
        plan = plan_segment_for_config(
            config_name="MT-2",
            segment_id="Bat_dong_san/137:SEG_000006",
            doc_id="Bat_dong_san/137",
            domain="Bat_dong_san",
            source_text=src,
            baseline_en="THE MINISTER OF CONSTRUCTION promulgates the plan.",
            v2_entities=ents,
            glossary_v2=self.glossary_v2,
        )
        self.assertFalse(plan["should_retranslate"])
        self.assertEqual(plan["skip_reason"], "baseline_already_satisfies_all_hints")

    def test_v2_normalizes_old_new_tones_uy_hoa_and_space_before_comma(self) -> None:
        gl = build_v2_glossary_index(
            [
                {"vi": "Ủy ban nhân dân cấp tỉnh", "en": "Provincial People's Committee", "label": "CO_QUAN", "frequency": 31, "preferred": True},
                {"vi": "Bộ Văn hóa, Thể thao và Du lịch", "en": "Ministry of Culture, Sports and Tourism", "label": "CO_QUAN", "frequency": 12, "preferred": True},
            ]
        )
        doc_mem = DocumentEntityMemory(
            [
                {
                    "doc_id": "DocT",
                    "canonical_vi": "Bộ Văn hóa, Thể thao và Du lịch",
                    "label": "CO_QUAN",
                    "locked_en": "Ministry of Culture, Sports and Tourism",
                    "match_source": "glossary_exact",
                    "count": 2,
                    "variants": ["Bộ Văn hóa, Thể thao và Du lịch"],
                    "linked_acronyms": [],
                }
            ]
        )
        src = "Uỷ ban nhân dân cấp tỉnh phối hợp bộ văn hoá , thể thao và du lịch."
        ents = [
            {"start": 0, "end": 24, "text": "Uỷ ban nhân dân cấp tỉnh", "label": "CO_QUAN"},
            {"start": 34, "end": 66, "text": "bộ văn hoá , thể thao và du lịch", "label": "CO_QUAN"},
        ]
        hints, _ = filter_entities_for_hints_v2(
            source_text=src,
            entities=ents,
            glossary_v2=gl,
            doc_id="DocT",
            doc_memory=doc_mem,
        )
        en_set = {h["en"] for h in hints}
        self.assertIn("Provincial People's Committee", en_set)
        self.assertIn("Ministry of Culture, Sports and Tourism", en_set)

    def test_cong_v2_catches_short_repetition_and_allows_flexible_agency_plural(self) -> None:
        self.assertTrue(has_short_repetition_loop("PP. THE GENERAL DEPUTY GENERAL DEPUTY GENERAL"))
        self.assertFalse(has_short_repetition_loop("The Ministry of Construction reports to the Government."))

        hint = {
            "label": "CO_QUAN",
            "vi": "Bộ Xây dựng",
            "en": "Ministry of Construction",
            "en_alternatives": ["Ministry of Construction"],
            "stripped_titles": ["Bộ trưởng"],
        }
        self.assertTrue(is_hint_satisfied_v2(hint, "The Minister of Construction issued Decision 11/CT-TTg."))
        self.assertTrue(is_hint_satisfied_v2(hint, "The Ministries of Construction coordinate."))

        bad_val = validate_retranslation_v2(
            source_vi="Bộ Xây dựng ban hành Chỉ thị 11/CT-TTg.",
            baseline_en="Construction Dept issued Directive 11/CT-TTg.",
            candidate_en="Ministry of Construction issued DEPUTY GENERAL DEPUTY GENERAL 11/CT-TTg.",
            accepted_hints=[hint],
            unsatisfied_hints=[hint],
            eos=True,
        )
        self.assertFalse(bad_val["accepted"])
        self.assertIn("repetition_loop_detected", bad_val["failures"])

    def test_mt3_entity_aware_mbr_rescues_when_greedy_fails_gate(self) -> None:
        hint = {
            "label": "CO_QUAN",
            "vi": "Bộ Xây dựng",
            "en": "Ministry of Construction",
            "en_alternatives": ["Ministry of Construction"],
            "stripped_titles": [],
            "doc_locked": False,
        }
        src = "1. Bộ Xây dựng ban hành Chỉ thị 11/CT-TTg ngày 23/4/2019."
        base = "1. Construction Department issued Directive 11/CT-TTg on April 23, 2019."
        # Candidate 0 (greedy) drops doc code -> fails Cổng v2; sample 1..3 pass cleanly
        cands = [
            {"mode": "greedy", "seed": None, "text": "1. The Ministry of Construction issued Directive on April 23, 2019.", "eos": True},
            {"mode": "sample_1", "seed": 101, "text": "1. The Ministry of Construction issued Directive 11/CT-TTg on April 23, 2019.", "eos": True},
            {"mode": "sample_2", "seed": 102, "text": "1. The Ministry of Construction issued Directive 11/CT-TTg on 23/4/2019.", "eos": True},
        ]
        res = select_entity_aware_mbr(
            source_vi=src,
            baseline_en=base,
            candidates=cands,
            accepted_hints=[hint],
            unsatisfied_hints=[hint],
        )
        self.assertEqual(res["decision"], "accepted_mbr")
        self.assertIn(res["selected_mode"], ("sample_1", "sample_2"))
        self.assertEqual(res["valid_count"], 2)
        self.assertGreater(sentence_chrf(res["final_en"], base), 70.0)

    def test_mt4_strict_doc_locking_triggers_on_synonym_drift(self) -> None:
        # Baseline uses a valid glossary alternative ("People's Committee of Province"),
        # NOT the Document Entity Table's canonical locked_en ("Provincial People's Committee").
        src = "Ủy ban nhân dân cấp tỉnh tổ chức thực hiện."
        base = "The People's Committee of Province organizes implementation."
        ents = [{"start": 0, "end": 24, "text": "Ủy ban nhân dân cấp tỉnh", "label": "CO_QUAN"}]

        plan_mt3 = plan_segment_for_config(
            config_name="MT-3",
            segment_id="Bat_dong_san/137:SEG_1",
            doc_id="Bat_dong_san/137",
            domain="Bat_dong_san",
            source_text=src,
            baseline_en=base,
            v2_entities=ents,
            glossary_v2=self.glossary_v2,
            doc_memory=self.doc_memory,
        )
        plan_mt4 = plan_segment_for_config(
            config_name="MT-4",
            segment_id="Bat_dong_san/137:SEG_1",
            doc_id="Bat_dong_san/137",
            domain="Bat_dong_san",
            source_text=src,
            baseline_en=base,
            v2_entities=ents,
            glossary_v2=self.glossary_v2,
            doc_memory=self.doc_memory,
        )
        # MT-3 accepts glossary synonym -> no trigger; MT-4 enforces single doc canonical -> triggers!
        self.assertFalse(plan_mt3["should_retranslate"])
        self.assertTrue(plan_mt4["should_retranslate"])
        self.assertEqual(plan_mt4["prompt_hints"][0]["en"], "Provincial People's Committee")

        sel = apply_gate_and_select(
            plan=plan_mt4,
            candidates=[
                {"mode": "greedy", "seed": None, "text": "The Provincial People's Committee organizes implementation.", "eos": True},
                {"mode": "sample_1", "seed": 101, "text": "The People's Committee of Province organizes implementation.", "eos": True},
            ],
        )
        self.assertEqual(sel["decision"], "accepted_doc_mbr")
        self.assertEqual(sel["selected_mode"], "greedy")
        self.assertEqual(sel["selected_doc_consistency_ratio"], 1.0)

    def test_run_eamt_v2_dry_run_all_4_configs_and_eval_eamt_compat(self) -> None:
        runner = _load_script("run_eamt_v2")
        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            seg_path = tdir / "segments.jsonl"
            v2_ner_path = tdir / "v2_ner.jsonl"
            gl_v1_path = tdir / "gl_v1.jsonl"
            gl_v2_path = tdir / "gl_v2.jsonl"
            doc_tbl_path = tdir / "doc_tbl.jsonl"
            out_dir = tdir / "out"

            seg_rows = [
                {
                    "segment_id": "Bat_dong_san/137:SEG_0",
                    "sample_id": "Bat_dong_san/137",
                    "domain": "Bat_dong_san",
                    "text": "Bộ Xây dựng triển khai Chỉ thị 11/CT-TTg.",
                    "hy_mt2_en": "Construction Dept deploys Directive 11/CT-TTg.",
                    "pred_b_entities": [{"start": 0, "end": 11, "text": "Bộ Xây dựng", "label": "CO_QUAN"}],
                },
                {
                    "segment_id": "Thu_tuc_to_tung/46:SEG_0",
                    "sample_id": "Thu_tuc_to_tung/46",
                    "domain": "Thu_tuc_to_tung",
                    "text": "Áp dụng Bộ luật Dân sự theo quy định.",
                    "hy_mt2_en": "Apply the Civil Statute as prescribed.",
                    "pred_b_entities": [],
                },
            ]
            ner_rows = [
                {
                    "segment_id": "Bat_dong_san/137:SEG_0",
                    "text": seg_rows[0]["text"],
                    "entities": [
                        {"start": 0, "end": 11, "text": "Bộ Xây dựng", "label": "CO_QUAN"},
                        {"start": 23, "end": 40, "text": "Chỉ thị 11/CT-TTg", "label": "VAN_BAN"},
                    ],
                },
                {
                    "segment_id": "Thu_tuc_to_tung/46:SEG_0",
                    "text": seg_rows[1]["text"],
                    "entities": [{"start": 8, "end": 22, "text": "Bộ luật Dân sự", "label": "VAN_BAN"}],
                },
            ]
            seg_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in seg_rows) + "\n", encoding="utf-8")
            v2_ner_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ner_rows) + "\n", encoding="utf-8")
            gl_v1_path.write_text(
                json.dumps({"vi": "Bộ Xây dựng", "en": "Ministry of Construction"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            gl_v2_rows = [
                {"vi": "Bộ Xây dựng", "en": "Ministry of Construction", "label": "CO_QUAN", "frequency": 20, "preferred": True},
                {"vi": "Bộ luật Dân sự", "en": "Civil Code", "label": "VAN_BAN", "frequency": 15, "preferred": True},
            ]
            gl_v2_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gl_v2_rows) + "\n", encoding="utf-8")
            doc_tbl_path.write_text(
                json.dumps(
                    {
                        "doc_id": "Bat_dong_san/137",
                        "canonical_vi": "Bộ Xây dựng",
                        "label": "CO_QUAN",
                        "locked_en": "Ministry of Construction",
                        "match_source": "glossary_exact",
                        "count": 2,
                        "variants": ["Bộ Xây dựng"],
                        "linked_acronyms": [],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            rc = runner.main(
                [
                    "--segments", str(seg_path),
                    "--v2-ner", str(v2_ner_path),
                    "--glossary-v1", str(gl_v1_path),
                    "--glossary-v2", str(gl_v2_path),
                    "--doc-entity-table", str(doc_tbl_path),
                    "--out-dir", str(out_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "SHA256SUMS.txt").exists())
            summary = json.loads((out_dir / "eamt_run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["configs_run"], ["MT-1", "MT-2", "MT-3", "MT-4"])
            # MT-1 only triggers SEG_0 (v1 has no VAN_BAN on Thu_tuc_to_tung); MT-2..4 trigger both!
            self.assertEqual(summary["configs"]["MT-1"]["triggered"], 1)
            self.assertEqual(summary["configs"]["MT-2"]["triggered"], 2)
            self.assertEqual(summary["configs"]["MT-3"]["triggered"], 2)
            self.assertEqual(summary["configs"]["MT-4"]["triggered"], 2)

            # Verify output JSONL plugs directly into eval_eamt.py without schema conversion!
            mt4_rows = [json.loads(l) for l in (out_dir / "mt4_v2_doc_mbr.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            recs = prepare_records(mt4_rows)
            ev = evaluate_eamt(recs, TermMemory.from_rows(gl_v2_rows))
            self.assertEqual(ev["segments"], 2)
            self.assertEqual(ev["primary"]["epr_name"], 1.0)

    def test_submit_kaggle_v2_eamt_dry_run_packages_cleanly(self) -> None:
        sub = _load_script("submit_kaggle_v2_eamt")
        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            t120 = tdir / "t120.jsonl"
            ner = tdir / "ner.jsonl"
            gl1 = tdir / "gl1.jsonl"
            gl2 = tdir / "gl2.jsonl"
            tbl = tdir / "tbl.jsonl"
            t120.write_text(
                json.dumps(
                    {
                        "segment_id": "Bat_dong_san/137:SEG_0",
                        "sample_id": "Bat_dong_san/137",
                        "domain": "Bat_dong_san",
                        "text": "Bộ Xây dựng triển khai.",
                        "hy_mt2_en": "Construction Dept deploys.",
                        "pred_b_entities": [],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            ner.write_text(
                json.dumps(
                    {
                        "segment_id": "Bat_dong_san/137:SEG_0",
                        "sample_id": "Bat_dong_san/137",
                        "domain": "Bat_dong_san",
                        "text": "Bộ Xây dựng triển khai.",
                        "entities": [{"start": 0, "end": 11, "text": "Bộ Xây dựng", "label": "CO_QUAN"}],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            gl1.write_text(json.dumps({"vi": "Bộ Xây dựng", "en": "Ministry of Construction"}) + "\n", encoding="utf-8")
            gl2.write_text(json.dumps({"vi": "Bộ Xây dựng", "en": "Ministry of Construction", "label": "CO_QUAN", "preferred": True}) + "\n", encoding="utf-8")
            tbl.write_text(json.dumps({"doc_id": "Bat_dong_san/137", "canonical_vi": "Bộ Xây dựng", "label": "CO_QUAN", "locked_en": "Ministry of Construction", "match_source": "glossary_exact", "count": 1, "variants": ["Bộ Xây dựng"], "linked_acronyms": []}) + "\n", encoding="utf-8")

            rc = sub.main(
                [
                    "--kernel", "abcdefgh234/legalner-v2-eamt-t63",
                    "--test120-baseline", str(t120),
                    "--vlsp-baseline-1403", str(t120),
                    "--vlsp-ner-1403", str(ner),
                    "--glossary-v1", str(gl1),
                    "--glossary-v2", str(gl2),
                    "--doc-entity-table", str(tbl),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

    def test_t64_pap_suite_generates_mt0_and_merges_doc_tables(self) -> None:
        sub = _load_script("submit_kaggle_v2_eamt")
        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            t120, ner, pap, gl1, gl2, tbl, ptbl = (tdir / f"{n}.jsonl" for n in ("t120", "ner", "pap", "gl1", "gl2", "tbl", "ptbl"))
            seg = {"segment_id": "Thu_tuc_to_tung/46:SEG_0", "sample_id": "Thu_tuc_to_tung/46", "domain": "Thu_tuc_to_tung", "text": "Tòa án nhân dân tối cao."}
            t120.write_text(json.dumps({**seg, "hy_mt2_en": "Supreme People's Court."}, ensure_ascii=False) + "\n", encoding="utf-8")
            ner.write_text(json.dumps({**seg, "entities": []}, ensure_ascii=False) + "\n", encoding="utf-8")
            pap.write_text(
                json.dumps({"segment_id": "PAP_NER/proc_0050:SEG_1", "text": "Nộp hồ sơ tại sở y tế .", "entities": [{"start": 14, "end": 21, "text": "sở y tế", "label": "CO_QUAN"}]}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            gl1.write_text(json.dumps({"vi": "Sở Y tế", "en": "Department of Health"}) + "\n", encoding="utf-8")
            gl2.write_text(json.dumps({"vi": "Sở Y tế", "en": "Department of Health", "label": "CO_QUAN", "preferred": True}) + "\n", encoding="utf-8")
            row = {"canonical_vi": "x", "label": "CO_QUAN", "locked_en": "", "match_source": "unmatched", "count": 1, "variants": ["x"], "linked_acronyms": []}
            tbl.write_text(json.dumps({**row, "doc_id": "Thu_tuc_to_tung/46"}) + "\n", encoding="utf-8")
            ptbl.write_text(json.dumps({**row, "doc_id": "PAP_NER/proc_0050"}) + "\n", encoding="utf-8")

            payload = sub.build_t63_suites_payload(
                test120_baseline=t120, vlsp_baseline_1403=t120, vlsp_ner_1403=ner, glossary_v1=gl1, glossary_v2=gl2,
                doc_entity_table=tbl, include_test120=False, domains=["Thu_tuc_to_tung"],
                domain_suite_name="thu_tuc_to_tung_4docs", pap_ner=pap, pap_doc_entity_table=ptbl,
            )
            names = [s["name"] for s in payload["suites"]]
            self.assertEqual(names, ["thu_tuc_to_tung_4docs", "pap_ner_mt_200"])
            vlsp, pap_suite = payload["suites"]
            self.assertFalse(vlsp["generate_missing_baseline"])
            self.assertEqual(vlsp["segments"][0]["hy_mt2_en"], "Supreme People's Court.")
            self.assertTrue(pap_suite["generate_missing_baseline"])
            self.assertEqual(pap_suite["configs"], ["MT-2", "MT-3", "MT-4"])
            self.assertEqual(pap_suite["segments"][0]["doc_id"], "PAP_NER/proc_0050")
            self.assertNotIn("hy_mt2_en", pap_suite["segments"][0])
            docs = {json.loads(l)["doc_id"] for l in payload["doc_entity_table_jsonl"].splitlines() if l.strip()}
            self.assertEqual(docs, {"Thu_tuc_to_tung/46", "PAP_NER/proc_0050"})

            ptbl.write_text(json.dumps({**row, "doc_id": "Thu_tuc_to_tung/46"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                sub.build_t63_suites_payload(
                    test120_baseline=t120, vlsp_baseline_1403=t120, vlsp_ner_1403=ner, glossary_v1=gl1, glossary_v2=gl2,
                    doc_entity_table=tbl, include_test120=False, domains=["Thu_tuc_to_tung"], pap_ner=pap, pap_doc_entity_table=ptbl,
                )


if __name__ == "__main__":
    unittest.main()
