"""T50: clean dynamic_glossary_train.jsonl into dynamic_glossary_clean.jsonl for the Stage 3 MT term memory.

Without --silver/--train-csv only the text rules run (View 3, v9, frequency-1 code-only, EN checks). With them the
cleaner also re-segments the source documents (segment_document_v2, as for silver) to find abbreviations taken from a
document code and names cut at a hard line break, and checks that the glossary is rebuilt exactly from the silver.

Outputs in --out-dir: dynamic_glossary_clean.jsonl, dynamic_glossary_dropped.jsonl (with reasons),
glossary_clean_stats.json and glossary_clean_report.md.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

from legalner_zero.v2.gliner_training import verify_not_human_eval_split
from legalner_zero.v2.glossary_clean import clean_glossary, index_occurrences, merge_key, primary_reason


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_context(silver_paths: list[Path], train_csv: Path) -> tuple[list[dict], dict[str, tuple[str, int]]]:
    from legalner_zero.v2.structure_v2 import segment_document_v2

    rows: list[dict] = []
    for path in silver_paths:
        split_rows = _read_jsonl(path)
        verify_not_human_eval_split(path, split_rows)
        split = "dev" if "dev" in path.stem else "train"
        rows.extend({**row, "split": split} for row in split_rows)
    wanted = {row["sample_id"] for row in rows}
    csv.field_size_limit(2**31 - 1)  # whole documents sit in one cell; sys.maxsize overflows a C long on Windows
    offsets: dict[str, tuple[str, int]] = {}
    with train_csv.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            if record["sample_id"] not in wanted:
                continue
            document = record["vietnamese_markdown"]
            for seg in segment_document_v2(
                document, sample_id=record["sample_id"], domain=record["category"], split="train_unlabeled"
            ):
                offsets[seg["segment_id"]] = (document, seg["start"])
    missing = [row["segment_id"] for row in rows if row["segment_id"] not in offsets]
    if missing:
        raise ValueError(f"{len(missing)} silver segments not found in {train_csv.name}, e.g. {missing[:3]}")
    return rows, offsets


def rebuild_check(rows: list[dict], occurrences: dict) -> dict:
    rebuilt = {key: len(occ) for key, occ in occurrences.items()}
    given = {(r["vi"], r["en"], r["label"]): int(r["frequency"]) for r in rows}
    return {
        "glossary_rebuilt_from_silver": rebuilt == given,
        "pairs_only_in_silver_dev": sum(1 for occ in occurrences.values() if all(o["split"] == "dev" for o in occ)),
    }


def audit_crosstab(audit_rows: list[dict], kept: list[dict], dropped: list[dict]) -> dict:
    status: dict[tuple, str] = {}
    for pair, verdict in [(p, "kept") for p in kept] + [(p, "dropped") for p in dropped]:
        for vi, en, label in pair["source_pairs"]:
            status[merge_key(vi, en, label)] = verdict
    table: dict[str, Counter] = defaultdict(Counter)
    for row in audit_rows:
        table[row["verdict"]][status.get(merge_key(row["vi"], row["en"], row["label"]), "missing")] += 1
    return {verdict: dict(counts) for verdict, counts in sorted(table.items())}


def build_stats(raw: list[dict], kept: list[dict], dropped: list[dict]) -> dict:
    primary = Counter(primary_reason(p["reasons"]) for p in dropped)
    any_reason = Counter(r for p in kept + dropped for r in p["reasons"])
    return {
        "input_pairs": len(raw),
        "input_by_label": dict(Counter(r["label"] for r in raw)),
        "input_frequency_1": sum(1 for r in raw if int(r["frequency"]) == 1),
        "merged_pairs": len(kept) + len(dropped),
        "kept_pairs": len(kept),
        "dropped_pairs": len(dropped),
        "kept_by_label": dict(Counter(p["label"] for p in kept)),
        "kept_occurrences": sum(p["frequency"] for p in kept),
        "dropped_occurrences": sum(p["frequency"] for p in dropped),
        "kept_code_only": sum(1 for p in kept if p["en_kind"] == "code_only"),
        "kept_vi_terms": len({(p["vi"].casefold(), p["label"]) for p in kept}),
        "kept_vi_terms_with_several_en": sum(1 for p in kept if p["preferred"] and p["en_alternatives"] > 1),
        "dropped_by_primary_reason": dict(primary.most_common()),
        "pairs_with_reason": dict(any_reason.most_common()),
    }


def _table(rows: list[tuple]) -> str:
    head, *body = rows
    lines = ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in body]
    return "\n".join(lines)


def write_report(path: Path, stats: dict, dropped: list[dict]) -> None:
    s = stats
    parts = [
        "# Glossary clean: thống kê tự sinh",
        "",
        f"Đầu vào `{s['input_name']}` (sha256 `{s['input_sha256'][:12]}`): {s['input_pairs']} cặp, "
        f"{s['input_frequency_1']} cặp tần suất 1. Gộp biến thể khoảng trắng, hoa/thường và vị trí dấu thanh còn "
        f"{s['merged_pairs']} cặp. Giữ **{s['kept_pairs']}**, bỏ **{s['dropped_pairs']}**.",
        "",
        _table([("Hạng mục", "Số cặp")] + [(k, v) for k, v in (
            ("Giữ: CO_QUAN", s["kept_by_label"].get("CO_QUAN", 0)),
            ("Giữ: VAN_BAN", s["kept_by_label"].get("VAN_BAN", 0)),
            ("Giữ: EN chỉ là số hiệu (tần suất ≥ 2)", s["kept_code_only"]),
            ("Giữ: số thuật ngữ VI khác nhau", s["kept_vi_terms"]),
            ("Giữ: thuật ngữ VI có nhiều bản dịch EN", s["kept_vi_terms_with_several_en"]),
        )]),
        "",
        "## Lý do bỏ (lý do chính, theo thứ tự view3 → v9 → context → freq1 → en)",
        "",
        _table([("Lý do", "Số cặp")] + list(s["dropped_by_primary_reason"].items())),
        "",
        "## Số cặp dính từng lý do (một cặp có thể dính nhiều lý do)",
        "",
        _table([("Lý do", "Số cặp")] + list(s["pairs_with_reason"].items())),
    ]
    if "glossary_rebuilt_from_silver" in s:
        parts += [
            "",
            f"Tái tạo glossary từ silver: **{'khớp' if s['glossary_rebuilt_from_silver'] else 'KHÔNG khớp'}**. "
            f"Số cặp chỉ xuất hiện trong silver_dev: {s['pairs_only_in_silver_dev']}.",
        ]
    if "audit_30" in s:
        verdicts = sorted({k for v in s["audit_30"].values() for k in v})
        parts += ["", "## Đối chiếu 30 cặp đã kiểm toán ở Gate 1 (trong mẫu: luật v9 bổ sung dựa một phần vào mẫu này)", ""]
        parts.append(_table([("Kết luận kiểm toán", *verdicts)] + [
            (verdict, *(counts.get(v, 0) for v in verdicts)) for verdict, counts in s["audit_30"].items()
        ]))
    parts += ["", "## Danh sách cặp bị bỏ", ""]
    parts.append(_table([("Tần suất", "Nhãn", "VI", "EN", "Lý do")] + [
        (p["frequency"], p["label"], p["vi"].replace("|", "/"), p["en"].replace("|", "/"), ", ".join(p["reasons"]))
        for p in dropped
    ]))
    path.write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--glossary", required=True, type=Path)
    parser.add_argument("--silver", nargs="*", type=Path, default=[], help="silver_train.jsonl silver_dev.jsonl")
    parser.add_argument("--train-csv", type=Path, help="VLSP en-vi-train.csv, source of the silver segments")
    parser.add_argument("--audit", type=Path, help="Gate 1 glossary_audit_30.jsonl, for a cross-tab only")
    parser.add_argument("--keep-en-violations", action="store_true", help="flag EN problems without dropping")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if bool(args.silver) != bool(args.train_csv):
        parser.error("--silver and --train-csv go together")

    raw = _read_jsonl(args.glossary)
    occurrences = known = None
    extra: dict = {}
    if args.silver:
        silver_rows, offsets = load_context(args.silver, args.train_csv)
        occurrences, known = index_occurrences(silver_rows, offsets)
        extra = rebuild_check(raw, occurrences)
        extra["silver_sha256"] = {p.name: _sha256(p) for p in args.silver}

    kept, dropped = clean_glossary(
        raw, occurrences=occurrences, known_entities=known, drop_en_violations=not args.keep_en_violations
    )
    stats = {
        "input_name": args.glossary.name,
        "input_sha256": _sha256(args.glossary),
        "context_rules": occurrences is not None,
        "drop_en_violations": not args.keep_en_violations,
        **build_stats(raw, kept, dropped),
        **extra,
    }
    if args.audit:
        stats["audit_30"] = audit_crosstab(_read_jsonl(args.audit), kept, dropped)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clean_fields = ("vi", "en", "label", "frequency", "en_kind", "preferred", "en_alternatives", "vi_variants", "splits")
    _write_jsonl(args.out_dir / "dynamic_glossary_clean.jsonl", [
        {k: p[k] for k in clean_fields if k in p} for p in kept
    ])
    _write_jsonl(args.out_dir / "dynamic_glossary_dropped.jsonl", [
        {**{k: p[k] for k in ("vi", "en", "label", "frequency", "reasons")},
         "primary_reason": primary_reason(p["reasons"]), "source_pairs": p["source_pairs"]}
        for p in dropped
    ])
    stats["output_sha256"] = _sha256(args.out_dir / "dynamic_glossary_clean.jsonl")
    (args.out_dir / "glossary_clean_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    write_report(args.out_dir / "glossary_clean_report.md", stats, dropped)
    print(json.dumps({k: v for k, v in stats.items() if k != "audit_30"}, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    main()
