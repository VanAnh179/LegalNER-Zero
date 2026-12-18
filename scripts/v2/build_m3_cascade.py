"""Build deterministic, label-free M3-cascade predictions from locked T52 (M1-full) and T53 (M2) outputs.

Escalation is decided strictly from the segment text and M1-full's predicted spans/scores (zero gold access):
  1. Long-citation cue: a legal document keyword appears in a text long enough to risk GLiNER's 12-token max_width.
  2. Uncertainty near threshold: any M1-full span lies within +/- margin of its locked threshold.
  3. Empty-with-cue: M1-full predicts 0 spans on text containing an explicit legal agency or document cue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from legalner_zero.v2.locked_eval import read_jsonl, write_jsonl, write_sha256sums
from legalner_zero.v2.score_extended import check_file

LONG_DOC_CUE_RE = re.compile(
    r"\b(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Pháp\s+lệnh|Quyết\s+định|"
    r"Hiệp\s+định|Công\s+ước|Treaty|Convention|Charter|Resolution|Directive|Protocol)\b",
    re.IGNORECASE,
)

EXPLICIT_LEGAL_CUE_RE = re.compile(
    r"\b(?:Chính\s+phủ|Quốc\s+hội|Ủy\s+ban|Tòa\s+án|Viện\s+kiểm\s+sát|"
    r"Bộ\s+[A-ZĐÀ-Ỹ]|Sở\s+[A-ZĐÀ-Ỹ]|Cục\s+[A-ZĐÀ-Ỹ]|"
    r"Bộ\s+luật|Luật\s+[A-ZĐÀ-Ỹ]|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Pháp\s+lệnh|"
    r"Convention|Treaty|Charter|Resolution)\b",
)

TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")


def should_escalate_to_m2(
    text: str,
    m1_entities: list[dict],
    *,
    thresholds: dict[str, float] | None = None,
    uncertainty_margin: float = 0.10,
    long_doc_min_remaining_tokens: int = 12,
) -> tuple[bool, list[str]]:
    """Return (escalate, reasons) purely from input text and M1-full predictions."""
    taus = thresholds or {"CO_QUAN": 0.60, "VAN_BAN": 0.45}
    reasons: list[str] = []

    # 1. Long legal citation cue that may exceed GLiNER's 12-token max_width ceiling.
    for match in LONG_DOC_CUE_RE.finditer(text):
        tail_tokens = TOKEN_RE.findall(text[match.start() :])
        if len(tail_tokens) >= long_doc_min_remaining_tokens:
            reasons.append("long_doc_cue")
            break

    # 2. Uncertain M1-full span near decision boundary.
    for ent in m1_entities:
        score = ent.get("score")
        label = ent.get("label")
        if isinstance(score, (int, float)) and label in taus:
            if abs(float(score) - float(taus[label])) <= uncertainty_margin:
                reasons.append("near_threshold_span")
                break

    # 3. M1-full predicts empty despite an explicit legal agency/document cue.
    if not m1_entities and EXPLICIT_LEGAL_CUE_RE.search(text):
        reasons.append("empty_with_legal_cue")

    return bool(reasons), reasons


def build_cascade_rows(
    m1_rows: list[dict],
    m2_rows: list[dict],
    *,
    thresholds: dict[str, float] | None = None,
    uncertainty_margin: float = 0.10,
) -> tuple[list[dict], dict]:
    """Combine M1-full and M2 rows into M3-cascade predictions with escalation statistics."""
    m2_by_id = {r["segment_id"]: r for r in m2_rows}
    out_rows: list[dict] = []
    reason_counts: dict[str, int] = {}
    escalated = 0

    for m1 in m1_rows:
        sid = m1["segment_id"]
        if sid not in m2_by_id:
            raise ValueError(f"M2 predictions missing segment_id {sid!r}")
        m2 = m2_by_id[sid]
        esc, reasons = should_escalate_to_m2(
            m1["text"],
            m1.get("entities", []),
            thresholds=thresholds,
            uncertainty_margin=uncertainty_margin,
        )
        if esc:
            escalated += 1
            for r in reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1
            chosen = m2.get("entities", [])
            source = "M2"
        else:
            chosen = m1.get("entities", [])
            source = "M1-full"

        out_rows.append(
            {
                "segment_id": sid,
                "text": m1["text"],
                "entities": chosen,
                "cascade_source": source,
                "cascade_reasons": reasons,
            }
        )

    total = len(out_rows)
    stats = {
        "rows": total,
        "escalated_to_m2": escalated,
        "escalation_rate": round(escalated / total, 4) if total else 0.0,
        "kept_m1": total - escalated,
        "reasons": dict(sorted(reason_counts.items())),
        "entities_total": sum(len(r["entities"]) for r in out_rows),
    }
    return out_rows, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m1-dir", required=True, type=Path, help="T52 predictions root (g2_gliner/predictions)")
    parser.add_argument("--m2-dir", required=True, type=Path, help="T53 M2 predictions root (g2_qwen_m2/predictions)")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for M3-cascade predictions")
    parser.add_argument("--uncertainty-margin", type=float, default=0.10)
    args = parser.parse_args(argv)

    splits = (
        ("tier_a", "dev40"),
        ("tier_a", "test120"),
        ("tier_b", "pap_ner_test_2000"),
        ("tier_b", "pap_ner_mt_200"),
        ("tier_c", "intlawner_test"),
    )
    summary: dict = {"uncertainty_margin": args.uncertainty_margin, "splits": {}}
    for tier, name in splits:
        m1_path = args.m1_dir / tier / name / "M1-full__no_context.jsonl"
        if not m1_path.is_file():
            continue
        m1_rows = read_jsonl(m1_path)
        for variant in ("raw", "view3"):
            m2_path = args.m2_dir / tier / name / f"M2__heading_only__{variant}.jsonl"
            if not m2_path.is_file():
                continue
            m2_rows = read_jsonl(m2_path)
            casc_rows, stats = build_cascade_rows(
                m1_rows, m2_rows, uncertainty_margin=args.uncertainty_margin
            )
            out_path = args.out_dir / "predictions" / tier / name / f"M3-cascade__{variant}.jsonl"
            write_jsonl(out_path, casc_rows)
            chk = check_file(out_path)
            if chk["problems"]:
                raise RuntimeError(f"Cascade format error in {out_path}: {chk['problems']}")
            summary["splits"][f"{tier}/{name}/{variant}"] = stats

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "m3_cascade_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
