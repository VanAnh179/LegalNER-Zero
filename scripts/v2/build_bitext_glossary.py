"""Rebuild the glossary EN side from the human VLSP translation and compare the new bilingual tier with the old one.

Input: entity rows with an EN span result (find_en_spans.py → "ner", merge_llm_en_spans.py → "llm"). For every silver
entity whose phrase was found in the aligned human EN sentence and verified, the pair (VI entity, human EN phrase) is a
glossary occurrence. The pairs then go through the same cleaner as the old glossary (View 3, v9, cut at a line break,
frequency-1 code-only, EN checks), so the two glossaries differ only in where the EN comes from.

New tier per entity (does not change silver):
- confirmed: the human translation holds a verified phrase for it;
- fused_title: the body is named through its head's title ("Bộ trưởng Bộ Tư pháp" -> "Minister of Justice"): the
  entity is translated, but the phrase is no glossary translation of it;
- rejected: a phrase was located but failed the checks (wrong level, title, number…);
- absent: the aligned EN has no phrase for it (or the finder missed it);
- no_en_text: the VI sentence aligned to nothing.

Outputs in --out-dir: bitext_glossary_clean.jsonl, bitext_glossary_dropped.jsonl, bitext_tier_stats.json,
bitext_tier_report.md.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from legalner_zero.v2.en_span_finder import fused_title_body  # noqa: E402
from legalner_zero.v2.glossary_clean import _normalize_text, clean_glossary  # noqa: E402

TIER_OF_STATUS = {"found": "confirmed", "rejected": "rejected", "no_en_text": "no_en_text"}


def entity_result(row: dict, methods: list[str]) -> dict:
    """First method that found a verified phrase wins; otherwise the first method's result."""
    results = [row.get(m) or {} for m in methods]
    for result in results:
        if result.get("status") == "found":
            return result
    return results[0]


def tier(result: dict, vi: str = "", label: str = "") -> str:
    if (result.get("status") == "rejected" and label == "CO_QUAN"
            and set(result.get("reasons", [])) <= {"title_leak", "body_type_mismatch"}
            and fused_title_body(vi, result.get("en", ""))):
        return "fused_title"
    return TIER_OF_STATUS.get(result.get("status", ""), "absent")


def _same_en(a: str, b: str) -> bool:
    norm = lambda s: " ".join(s.casefold().replace("’", "'").replace("the ", "").split())  # noqa: E731
    return norm(a) == norm(b)


def build(rows: list[dict], methods: list[str], silver_rows: list[dict] | None, offsets: dict | None) -> dict:
    occurrences: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    known: set[str] = set()
    silver_entities = {}
    if silver_rows is not None:
        for srow in silver_rows:
            for i, ent in enumerate(srow["entities"]):
                known.add(_normalize_text(ent["text"]))
                silver_entities[(srow["segment_id"], i)] = (srow, ent)

    pair_freq: Counter[tuple[str, str, str]] = Counter()
    pair_docs: dict[tuple[str, str, str], set] = defaultdict(set)
    teacher_by_pair: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    crosstab: Counter[tuple[str, str, str]] = Counter()
    teacher_agree: Counter[str] = Counter()
    per_row = []
    for row in rows:
        result = entity_result(row, methods)
        new_tier = tier(result, row["vi"], row["label"])
        old_tier = f"{row.get('consensus_tier')}/{'bilingual' if row.get('bilingual_matched') else 'mono'}"
        crosstab[(row["label"], old_tier, new_tier)] += 1
        teacher = row.get("teacher_gloss") or ""
        if new_tier == "confirmed":
            key = (row["vi"], result["en"], row["label"])
            pair_freq[key] += 1
            pair_docs[key].add(row["segment_id"].split(":")[0])
            if teacher:
                teacher_by_pair[key][teacher] += 1
                teacher_agree["same" if _same_en(teacher, result["en"]) else "different"] += 1
            else:
                teacher_agree["no_teacher_gloss"] += 1
            if offsets is not None:
                srow, ent = silver_entities[(row["segment_id"], row["entity_index"])]
                document, seg_start = offsets[row["segment_id"]]
                start, end = seg_start + ent["start"], seg_start + ent["end"]
                occurrences[key].append({"split": row.get("split", ""), "segment_id": row["segment_id"],
                                         "before": document[max(0, start - 60) : start],
                                         "after": document[end : end + 60]})
        per_row.append({"segment_id": row["segment_id"], "entity_index": row["entity_index"], "vi": row["vi"],
                        "label": row["label"], "old_tier": old_tier, "new_tier": new_tier,
                        "en_human": result.get("en", ""), "teacher_gloss": teacher,
                        "reasons": result.get("reasons", [])})

    pairs = [{"vi": vi, "en": en, "label": label, "frequency": n} for (vi, en, label), n in pair_freq.items()]
    kept, dropped = clean_glossary(pairs, occurrences=occurrences if offsets is not None else None,
                                   known_entities=known)
    for pair in kept + dropped:
        pair["documents"] = len(set().union(*(pair_docs.get(tuple(src), set()) for src in pair["source_pairs"])))
    _prefer_by_documents(kept)
    for pair in kept + dropped:
        teachers: Counter = Counter()
        for src in pair["source_pairs"]:
            teachers.update(teacher_by_pair.get(tuple(src), {}))
        pair["teacher_glosses"] = dict(teachers.most_common())
        pair["source"] = "human_translation"
    return {"kept": kept, "dropped": dropped, "crosstab": crosstab, "teacher_agree": teacher_agree, "rows": per_row}


def _prefer_by_documents(kept: list[dict]) -> None:
    """Preferred EN of a VI term: used in most documents, then most often (a typo repeated in one long document,
    "Ministry of Natural Resources and Envirionment", must not win over the spelling other documents use)."""
    by_vi: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for pair in kept:
        by_vi[(_normalize_text(pair["vi"]), pair["label"])].append(pair)
    for members in by_vi.values():
        translations = [p for p in members if p["en_kind"] == "translation"] or members
        best = min(translations, key=lambda p: (-p["documents"], -p["frequency"], p["en"]))
        for p in members:
            p["preferred"] = p is best


def compare_with_old(kept: list[dict], old_kept: list[dict]) -> dict:
    """Old (teacher) clean glossary vs new (human) clean glossary, on the preferred EN of each VI term."""
    def preferred(pairs):
        return {(_normalize_text(p["vi"]), p["label"]): p["en"] for p in pairs if p.get("preferred", True)}
    old, new = preferred(old_kept), preferred(kept)
    both = old.keys() & new.keys()
    return {
        "old_vi_terms": len(old), "new_vi_terms": len(new), "shared_vi_terms": len(both),
        "shared_same_en": sum(_same_en(old[k], new[k]) for k in both),
        "only_old": len(old.keys() - new.keys()), "only_new": len(new.keys() - old.keys()),
        "examples_different_en": [
            {"vi": k[0], "label": k[1], "old_en": old[k], "new_en": new[k]}
            for k in sorted(both) if not _same_en(old[k], new[k])
        ][:40],
    }


def stats_and_report(out: dict, methods: list[str], old_cmp: dict | None) -> tuple[dict, str]:
    rows = out["rows"]
    by_label_tier = Counter((r["label"], r["new_tier"]) for r in rows)
    old_bilingual = [r for r in rows if r["old_tier"].endswith("/bilingual")]
    old_mono = [r for r in rows if r["old_tier"].endswith("/mono")]
    flips = {
        "old_bilingual_not_confirmed": sum(r["new_tier"] not in ("confirmed", "fused_title") for r in old_bilingual),
        "old_mono_confirmed": sum(r["new_tier"] in ("confirmed", "fused_title") for r in old_mono),
        "old_bilingual": len(old_bilingual), "old_mono": len(old_mono),
    }
    stats = {
        "methods": methods,
        "entities": len(rows),
        "new_tier_by_label": {f"{lab}/{t}": n for (lab, t), n in sorted(by_label_tier.items())},
        "crosstab_label_old_new": {f"{lab} | {old} -> {new}": n for (lab, old, new), n in sorted(out["crosstab"].items())},
        "tier_flips": flips,
        "teacher_gloss_vs_human": dict(out["teacher_agree"]),
        "glossary_kept": len(out["kept"]), "glossary_dropped": len(out["dropped"]),
        "glossary_kept_by_label": dict(Counter(p["label"] for p in out["kept"])),
        "glossary_kept_occurrences": sum(p["frequency"] for p in out["kept"]),
        "glossary_dropped_by_reason": dict(Counter(p["reasons"][0] for p in out["dropped"]).most_common()),
        "compare_old_glossary": old_cmp,
    }
    n = len(rows)
    lines = [
        "# Tier song ngữ mới (từ bản dịch người) so với tier cũ",
        "",
        f"Phương pháp tìm cụm EN: {', '.join(methods)}. {n} thực thể silver.",
        "",
        "| Nhãn | confirmed | fused_title | rejected | absent | no_en_text |",
        "|---|---|---|---|---|---|",
    ]
    for lab in ("CO_QUAN", "VAN_BAN"):
        lines.append(f"| {lab} | " + " | ".join(str(by_label_tier.get((lab, t), 0)) for t in
                                               ("confirmed", "fused_title", "rejected", "absent", "no_en_text")) + " |")
    lines += [
        "",
        f"- Tier cũ song ngữ (View 2 khớp) nhưng không xác nhận được trong bản dịch người: "
        f"{flips['old_bilingual_not_confirmed']}/{flips['old_bilingual']}.",
        f"- Tier cũ đơn ngữ nhưng xác nhận được: {flips['old_mono_confirmed']}/{flips['old_mono']}.",
        f"- Glossary teacher vs cụm người dịch (thực thể confirmed): {dict(out['teacher_agree'])}.",
        f"- Glossary mới: giữ {stats['glossary_kept']} cặp ({stats['glossary_kept_occurrences']} lần xuất hiện), "
        f"bỏ {stats['glossary_dropped']}.",
        "",
        "## Bảng chéo (nhãn | tier cũ -> tier mới)",
        "",
        "| Nhãn | Tier cũ | Tier mới | Số |",
        "|---|---|---|---|",
    ]
    lines += [f"| {lab} | {old} | {new} | {c} |" for (lab, old, new), c in sorted(out["crosstab"].items())]
    if old_cmp:
        lines += ["", "## So với glossary sạch cũ (EN ưu tiên của từng thuật ngữ VI)", "",
                  f"Chung {old_cmp['shared_vi_terms']} thuật ngữ, cùng EN {old_cmp['shared_same_en']}; "
                  f"chỉ cũ có {old_cmp['only_old']}, chỉ mới có {old_cmp['only_new']}.", "",
                  "| VI | cũ (teacher) | mới (người dịch) |", "|---|---|---|"]
        lines += [f"| {e['vi']} | {e['old_en']} | {e['new_en']} |" for e in old_cmp["examples_different_en"][:25]]
    return stats, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="entity rows with the span results")
    parser.add_argument("--methods", nargs="+", default=["llm", "ner"], help="result fields, in order of trust")
    parser.add_argument("--silver", nargs="*", type=Path, default=[], help="silver_train.jsonl silver_dev.jsonl")
    parser.add_argument("--train-csv", type=Path, help="for the cut-at-line-break context rule")
    parser.add_argument("--old-glossary", type=Path, help="dynamic_glossary_clean.jsonl, for the comparison")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in args.input.open(encoding="utf-8")]
    silver_rows = offsets = None
    if args.silver and args.train_csv:
        from clean_dynamic_glossary import load_context

        silver_rows, offsets = load_context(args.silver, args.train_csv)
    out = build(rows, args.methods, silver_rows, offsets)
    old_cmp = None
    if args.old_glossary:
        old_kept = [json.loads(line) for line in args.old_glossary.open(encoding="utf-8")]
        old_cmp = compare_with_old(out["kept"], old_kept)
    stats, report = stats_and_report(out, args.methods, old_cmp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in (("bitext_glossary_clean.jsonl", out["kept"]), ("bitext_glossary_dropped.jsonl", out["dropped"]),
                        ("entity_bitext_tier.jsonl", out["rows"])):
        with (args.out_dir / name).open("w", encoding="utf-8", newline="\n") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    (args.out_dir / "bitext_tier_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    (args.out_dir / "bitext_tier_report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
