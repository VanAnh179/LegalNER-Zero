"""T58 deep zero-shot NER diagnostics:
  (2) OOD & Cross-lingual Paired Bootstrap (M1-full vs M1-biling vs M1-mono on PAP_NER 2,000 & IntLawNER 605).
  (3) Post-hoc diagnostic M3-surgical (0s GPU, cleanly separated from g2-v1): keep 100% of M1-full spans and
      surgically insert/replace >12-token spans from M2 on sentences containing legal-document cues.
  (4b) English-framed K=0 prompt builder for M2 on IntLawNER 605 (separating QLoRA weight forgetting vs prompt language).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from legalner_zero.score import read_entities
from legalner_zero.v2.guideline_schema import verify_zero_shot_purity
from legalner_zero.v2.locked_eval import read_jsonl, write_jsonl, write_sha256sums
from legalner_zero.v2.score_extended import check_file, paired_bootstrap, score_extended

LONG_DOC_CUE_RE = re.compile(
    r"\b(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Pháp\s+lệnh|Quyết\s+định|"
    r"Hiệp\s+định|Công\s+ước|Ủy\s+ban|Hội\s+đồng|"
    r"Treaty|Convention|Charter|Resolution|Directive|Protocol|Statute|Covenant|Act)\b",
    re.IGNORECASE,
)

TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")


def count_gliner_tokens(span_text: str) -> int:
    return len(TOKEN_RE.findall(span_text))


def _spans_overlap(a: dict, b: dict) -> bool:
    return min(int(a["end"]), int(b["end"])) > max(int(a["start"]), int(b["start"]))


def build_m3_surgical_rows(
    m1_rows: list[dict],
    m2_rows: list[dict],
    *,
    min_tokens_for_m2: int = 13,
) -> tuple[list[dict], dict]:
    """Post-hoc diagnostic M3-surgical: keep M1-full intact; only graft >12-token M2 spans on cued sentences."""
    m2_by_id = {r["segment_id"]: r for r in m2_rows}
    out_rows: list[dict] = []
    cued_segments = 0
    modified_segments = 0
    grafted_spans = 0
    replaced_m1_spans = 0

    for m1 in m1_rows:
        sid = m1["segment_id"]
        if sid not in m2_by_id:
            raise ValueError(f"M2 missing segment_id {sid!r}")
        text = m1["text"]
        m1_ents = [dict(e) for e in m1.get("entities", [])]
        m2_ents = m2_by_id[sid].get("entities", [])

        has_cue = bool(LONG_DOC_CUE_RE.search(text))
        if has_cue:
            cued_segments += 1
            long_m2 = [
                {
                    "start": int(e["start"]),
                    "end": int(e["end"]),
                    "text": text[int(e["start"]) : int(e["end"])],
                    "label": e["label"],
                    "source": "M2_gt12",
                }
                for e in m2_ents
                if count_gliner_tokens(text[int(e["start"]) : int(e["end"])]) >= min_tokens_for_m2
            ]
        else:
            long_m2 = []

        if long_m2:
            kept_m1 = []
            for e in m1_ents:
                if any(_spans_overlap(e, lm) for lm in long_m2):
                    replaced_m1_spans += 1
                else:
                    kept_m1.append(e)
            merged = sorted(kept_m1 + long_m2, key=lambda x: (int(x["start"]), int(x["end"]), str(x["label"])))
            modified_segments += 1
            grafted_spans += len(long_m2)
            source_tag = "M3-surgical"
        else:
            merged = m1_ents
            source_tag = "M1-full"

        out_rows.append(
            {
                "segment_id": sid,
                "text": text,
                "entities": merged,
                "surgical_source": source_tag,
                "cued_for_long_span": has_cue,
            }
        )

    total = len(out_rows)
    stats = {
        "rows": total,
        "cued_segments": cued_segments,
        "cue_rate": round(cued_segments / total, 4) if total else 0.0,
        "modified_segments": modified_segments,
        "grafted_m2_gt12_spans": grafted_spans,
        "replaced_overlapping_m1_spans": replaced_m1_spans,
        "entities_total": sum(len(r["entities"]) for r in out_rows),
    }
    return out_rows, stats


def build_gollie_zero_shot_messages_en(text: str, *, heading: str = "") -> list[dict[str, str]]:
    """Strict K=0 English-framed prompt for M2 on IntLawNER (0 demonstrations, same 2 canonical labels)."""
    system_prompt = (
        "You are a legal named entity recognition system operating strictly in zero-shot mode (K=0).\n"
        "Extract ONLY two entity types from the target text and return valid compact JSON: "
        '{"entities": [{"text": "<exact substring>", "label": "CO_QUAN" | "VAN_BAN"}]}.\n'
        "Label definitions:\n"
        "- CO_QUAN: Named government agency, ministry, court, legislature, international organization, "
        "or official state body. Exclude personal titles and generic unnamed agency phrases.\n"
        "- VAN_BAN: Named statutory law, code, decree, treaty, international convention, charter, "
        "resolution, or formal legal instrument cited in the text. Include full official title and "
        "adoption date/number when directly attached; exclude standalone article/clause numbers, "
        "court judgments/cases, and self-referential generic mentions.\n"
        "Rules:\n"
        "1. Every `text` must be copied verbatim from the target text.\n"
        "2. List every qualifying entity mention. If none exist, return {\"entities\": []}.\n"
        "3. Output ONLY the JSON object with no explanation or markdown fences."
    )
    user_parts = []
    if heading.strip():
        user_parts.append(f"Section heading: {heading.strip()}")
    user_parts.append(f"Target text:\n{text}")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
    verify_zero_shot_purity(messages)
    return messages


def _load_map(path: Path, labels_filter: set[str] | None = None):
    m = read_entities(path)
    if labels_filter is not None:
        m = {sid: {e for e in ents if e[2] in labels_filter} for sid, ents in m.items()}
    return m


def run_offline_t58(root: Path, out_dir: Path) -> dict:
    """Execute T58 (2) OOD/cross-lingual bootstrap and T58 (3) post-hoc M3-surgical completely offline (0s GPU)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gliner_p = root / "outputs/v2/g2_gliner_kaggle/g2_gliner/predictions"
    m2_p = root / "outputs/v2/g2_qwen_kaggle/m2/g2_qwen_m2/predictions"

    gold_dev40 = _load_map(root / "data/annotations/dev40_reviewed_labels.jsonl")
    gold_test120 = _load_map(root / "data/annotations/test120_reviewed_labels.jsonl")
    gold_tier_a = {**gold_dev40, **gold_test120}
    gold_pap2000 = _load_map(root / "outputs/v2/benchmarks/pap_ner/pap_ner_test_2000.jsonl")
    gold_pap_mt200 = _load_map(root / "outputs/v2/benchmarks/pap_ner/pap_ner_mt_200.jsonl")
    gold_intlaw = _load_map(root / "outputs/v2/benchmarks/intlawner/intlawner_test_mapped.jsonl", {"VAN_BAN"})

    # --- Part (2): Paired Bootstrap 2,000 resamples for M1-full vs M1-biling vs M1-mono on PAP_NER & IntLawNER ---
    m1_pap = {
        k: _load_map(gliner_p / f"tier_b/pap_ner_test_2000/{k}__no_context.jsonl")
        for k in ("M1-mono", "M1-biling", "M1-full")
    }
    m1_intlaw = {
        k: _load_map(gliner_p / f"tier_c/intlawner_test/{k}__no_context.jsonl", {"VAN_BAN"})
        for k in ("M1-mono", "M1-biling", "M1-full")
    }

    ood_bootstrap = {
        "n_resamples": 2000,
        "seed": 20261215,
        "pap_ner_2000": {
            "scores": {k: score_extended(gold_pap2000, m1_pap[k]) for k in m1_pap},
            "M1-biling_vs_M1-mono": paired_bootstrap(gold_pap2000, m1_pap["M1-mono"], m1_pap["M1-biling"], n_resamples=2000, seed=20261215),
            "M1-full_vs_M1-mono": paired_bootstrap(gold_pap2000, m1_pap["M1-mono"], m1_pap["M1-full"], n_resamples=2000, seed=20261215),
            "M1-full_vs_M1-biling": paired_bootstrap(gold_pap2000, m1_pap["M1-biling"], m1_pap["M1-full"], n_resamples=2000, seed=20261215),
        },
        "intlawner_605_van_ban": {
            "scores": {k: score_extended(gold_intlaw, m1_intlaw[k]) for k in m1_intlaw},
            "M1-biling_vs_M1-mono": paired_bootstrap(gold_intlaw, m1_intlaw["M1-mono"], m1_intlaw["M1-biling"], n_resamples=2000, seed=20261215),
            "M1-full_vs_M1-mono": paired_bootstrap(gold_intlaw, m1_intlaw["M1-mono"], m1_intlaw["M1-full"], n_resamples=2000, seed=20261215),
            "M1-full_vs_M1-biling": paired_bootstrap(gold_intlaw, m1_intlaw["M1-biling"], m1_intlaw["M1-full"], n_resamples=2000, seed=20261215),
        },
    }
    (out_dir / "t58_ood_m1_ablation_bootstrap.json").write_text(
        json.dumps(ood_bootstrap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # --- Part (3): Post-hoc diagnostic M3-surgical (0s GPU, separate from g2-v1) ---
    surgical_dir = out_dir / "m3_surgical"
    surgical_stats: dict = {"diagnostic_only": True, "not_part_of_locked_g2_v1": True, "splits": {}, "scores": {}, "bootstrap_vs_m1_full": {}}

    splits = (
        ("tier_a", "dev40", gold_dev40, None),
        ("tier_a", "test120", gold_test120, None),
        ("tier_b", "pap_ner_test_2000", gold_pap2000, None),
        ("tier_b", "pap_ner_mt_200", gold_pap_mt200, None),
        ("tier_c", "intlawner_test", gold_intlaw, {"VAN_BAN"}),
    )

    m1_maps_by_split: dict[str, dict] = {}
    surg_maps_by_split: dict[tuple[str, str], dict] = {}
    for tier, name, gold_map, lbl_filter in splits:
        m1_path = gliner_p / tier / name / "M1-full__no_context.jsonl"
        m1_rows = read_jsonl(m1_path)
        m1_maps_by_split[name] = _load_map(m1_path, lbl_filter)
        for variant in ("raw", "view3"):
            m2_path = m2_p / tier / name / f"M2__heading_only__{variant}.jsonl"
            m2_rows = read_jsonl(m2_path)
            s_rows, st = build_m3_surgical_rows(m1_rows, m2_rows, min_tokens_for_m2=13)
            out_p = surgical_dir / "predictions" / tier / name / f"M3-surgical__{variant}.jsonl"
            write_jsonl(out_p, s_rows)
            chk = check_file(out_p)
            if chk["problems"]:
                raise RuntimeError(f"M3-surgical format error in {out_p}: {chk['problems']}")
            s_map = _load_map(out_p, lbl_filter)
            surg_maps_by_split[(name, variant)] = s_map
            surgical_stats["splits"][f"{tier}/{name}/{variant}"] = st
            surgical_stats["scores"][f"{tier}/{name}/{variant}"] = score_extended(gold_map, s_map)
            surgical_stats["bootstrap_vs_m1_full"][f"{tier}/{name}/{variant}"] = paired_bootstrap(
                gold_map, m1_maps_by_split[name], s_map, n_resamples=2000, seed=20261215
            )

    # Combined Tier A (dev40+test120 = 160)
    m1_a = {**m1_maps_by_split["dev40"], **m1_maps_by_split["test120"]}
    for variant in ("raw", "view3"):
        s_a = {**surg_maps_by_split[("dev40", variant)], **surg_maps_by_split[("test120", variant)]}
        surgical_stats["scores"][f"tier_a/combined_160/{variant}"] = score_extended(gold_tier_a, s_a)
        surgical_stats["bootstrap_vs_m1_full"][f"tier_a/combined_160/{variant}"] = paired_bootstrap(
            gold_tier_a, m1_a, s_a, n_resamples=2000, seed=20261215
        )

    # Count exact hits on the 7 Tier A >12-token gold spans
    text_by_sid = {
        r["segment_id"]: r["text"]
        for r in read_jsonl(root / "outputs/v2/g2_eval_inputs/tier_a_dev40.jsonl")
        + read_jsonl(root / "outputs/v2/g2_eval_inputs/tier_a_test120.jsonl")
    }
    gt12 = [
        (sid, s, e, lab)
        for sid, ents in sorted(gold_tier_a.items())
        for s, e, lab in sorted(ents)
        if count_gliner_tokens(text_by_sid[sid][s:e]) > 12
    ]
    s_a_v3 = {**surg_maps_by_split[("dev40", "view3")], **surg_maps_by_split[("test120", "view3")]}
    surgical_stats["tier_a_gt12_exact_hits"] = {
        "total_gt12": len(gt12),
        "M1-full": sum(1 for sid, s, e, lab in gt12 if (s, e, lab) in m1_a[sid]),
        "M3-surgical+View3": sum(1 for sid, s, e, lab in gt12 if (s, e, lab) in s_a_v3[sid]),
    }

    (surgical_dir / "t58_m3_surgical_summary.json").write_text(
        json.dumps(surgical_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(surgical_dir)
    return {"ood_bootstrap": ood_bootstrap, "m3_surgical": surgical_stats}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v2/t58_diagnostics"))
    args = parser.parse_args(argv)

    res = run_offline_t58(args.root.resolve(), args.out_dir.resolve())
    ood = res["ood_bootstrap"]
    print("=== T58 (2) OOD & Cross-lingual Paired Bootstrap (2,000 resamples) ===")
    for bench, metric in [("pap_ner_2000", "exact_micro_f1"), ("pap_ner_2000", "iou_micro_f1"), ("intlawner_605_van_ban", "exact_VAN_BAN_f1"), ("intlawner_605_van_ban", "iou_micro_f1")]:
        print(f"  [{bench} · {metric}]")
        for cmp_name in ("M1-biling_vs_M1-mono", "M1-full_vs_M1-mono", "M1-full_vs_M1-biling"):
            m = ood[bench][cmp_name]["metrics"][metric]
            print(
                f"    {cmp_name:22s}: A=[{m['A']['low']:.4f},{m['A']['high']:.4f}] "
                f"B=[{m['B']['low']:.4f},{m['B']['high']:.4f}] "
                f"B-A=[{m['B_minus_A']['low']:+.4f},{m['B_minus_A']['high']:+.4f}] p(B<=A)={m['p_B_not_better']:.4f}"
            )

    ms = res["m3_surgical"]
    print("\n=== T58 (3) Post-hoc Diagnostic M3-surgical (+View 3) vs M1-full ===")
    print("  Tier A >12-tok gold spans exact hits:", ms["tier_a_gt12_exact_hits"])
    for key in ("tier_a/dev40/view3", "tier_a/test120/view3", "tier_a/combined_160/view3", "tier_b/pap_ner_test_2000/view3", "tier_c/intlawner_test/view3"):
        sc = ms["scores"][key]
        bs = ms["bootstrap_vs_m1_full"][key]["metrics"]["exact_VAN_BAN_f1" if "intlawner" in key else "exact_micro_f1"]
        scope = "VAN_BAN" if "intlawner" in key else "micro"
        print(
            f"  {key:32s}: ExF1={sc[scope]['exact']['f1']:.4f} IoUF1={sc[scope]['iou']['f1']:.4f} "
            f"(B-A=[{bs['B_minus_A']['low']:+.4f},{bs['B_minus_A']['high']:+.4f}], p={bs['p_B_not_better']:.4f})"
        )


if __name__ == "__main__":
    main()
