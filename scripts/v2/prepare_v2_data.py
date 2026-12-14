"""Prepare leak-free VLSP silver candidates and external legal benchmark splits (PAP_NER, IntLawNER)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable

from legalner_zero.v2.data_prep import (
    INTLAWNER_DEFAULT_LABEL_MAP,
    PAP_NER_LABEL_MAP,
    map_intlawner_records,
    map_pap_ner_records,
    prepare_silver_candidates,
    verify_silver_split,
)
from legalner_zero.v2.structure_v2 import segment_document_v2


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _load_vlsp_train_bilingual_segments(train_csv: Path) -> list[dict]:
    """Segment bilingual VLSP train CSV rows and pair each Vietnamese segment with its document English text."""
    csv.field_size_limit(10_000_000)
    segments: list[dict] = []
    with train_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "category", "vietnamese_markdown", "english_markdown"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{train_csv.name}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            vi_text = row["vietnamese_markdown"]
            en_text = row["english_markdown"]
            if not vi_text.strip() or not en_text.strip():
                continue
            doc_segs = segment_document_v2(
                vi_text,
                sample_id=row["sample_id"],
                domain=row["category"],
                split="train_unlabeled",
            )
            en_lines = [ln.strip() for ln in en_text.splitlines() if ln.strip()]
            for seg in doc_segs:
                seg["en_text"] = en_text
                seg["en_line_count"] = len(en_lines)
                segments.append(seg)
    return segments


def run_vlsp_silver_mode(args: argparse.Namespace) -> None:
    forbidden_texts: list[str] = []
    forbidden_ids: set[str] = set()
    for path in args.exclude_samples:
        for row in read_jsonl(path):
            if "text" in row:
                forbidden_texts.append(row["text"])
            if "sample_id" in row:
                forbidden_ids.add(row["sample_id"])

    if args.train_csv:
        train_rows = _load_vlsp_train_bilingual_segments(args.train_csv)
    elif args.segments_jsonl:
        train_rows = read_jsonl(args.segments_jsonl)
    else:
        raise ValueError("Specify either --train-csv or --segments-jsonl for vlsp-silver mode")

    silver_train, silver_dev, stats = prepare_silver_candidates(
        train_rows,
        forbidden_texts,
        forbidden_sample_ids=forbidden_ids,
        target_train=args.target_train,
        target_dev=args.target_dev,
        seed=args.seed,
    )
    checks = verify_silver_split(silver_train, silver_dev, forbidden_texts)
    out_dir: Path = args.out_dir
    n_train = write_jsonl(out_dir / "silver_train_candidates.jsonl", silver_train)
    n_dev = write_jsonl(out_dir / "silver_dev_candidates.jsonl", silver_dev)
    source = args.train_csv or args.segments_jsonl
    report = {
        "stats": stats,
        "silver_train": n_train,
        "silver_dev": n_dev,
        "checks": checks,
        "all_checks_zero": not any(checks.values()),
        "similarity": "r = 2*LCS/(len_a+len_b) on NFC, lowercased, whitespace-collapsed text; duplicate if r >= 0.85",
        "seed": args.seed,
        "documents": {
            "train": len({r["sample_id"] for r in silver_train}),
            "dev": len({r["sample_id"] for r in silver_dev}),
        },
        "segments_by_domain": {
            "train": dict(sorted(Counter(r["domain"] for r in silver_train).items())),
            "dev": dict(sorted(Counter(r["domain"] for r in silver_dev).items())),
        },
        "inputs": {
            "source": {"file": source.name, "sha256": _sha256(source)},
            "exclude_samples": [
                {"file": path.name, "rows": len(read_jsonl(path)), "sha256": _sha256(path)}
                for path in args.exclude_samples
            ],
        },
        "outputs_sha256": {
            name: _sha256(out_dir / name)
            for name in ("silver_train_candidates.jsonl", "silver_dev_candidates.jsonl")
        },
    }
    (out_dir / "prep_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["all_checks_zero"]:
        raise SystemExit(f"Leakage/duplicate checks failed, see {out_dir / 'prep_stats.json'}: {checks}")
    print(f"Prepared {n_train} silver_train and {n_dev} silver_dev candidates -> {out_dir}")


# Revisions of the Hugging Face dataset repos inspected for T39 (pinned for reproducibility).
PAP_NER_REVISION = "7a0f6b1233667702925baa69c07c55d5d26eb6cd"
INTLAWNER_REVISION = "3783998d9f3f97c62b801aff91b6010e6d412f6d"


def _download(hf_repo: str, filename: str, revision: str, dest_dir: Path) -> tuple[Path, str]:
    """Download one file of a Hugging Face dataset repo at a fixed revision; return (path, sha256)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    url = f"https://huggingface.co/datasets/{hf_repo}/resolve/{revision}/{filename}"
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as handle:
        shutil.copyfileobj(resp, handle)
        expected = resp.headers.get("Content-Length")
    if expected is not None and part.stat().st_size != int(expected):
        raise OSError(f"{filename}: got {part.stat().st_size} bytes, expected {expected}")
    part.replace(dest)
    return dest, _sha256(dest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pap_ner_conll(path: Path) -> list[dict]:
    """Parse PAP_NER CoNLL (WORD POS CHUNK NER NER2); keep the first NER layer, turn VnCoreNLP '_' into spaces."""
    records: list[dict] = []
    tokens: list[str] = []
    tags: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            parts = line.split()
            if not parts:
                if tokens:
                    records.append({"tokens": tokens, "ner_tags": tags})
                    tokens, tags = [], []
                continue
            if len(parts) < 4:
                raise ValueError(f"{path.name}:{lineno}: expected >=4 columns, got {len(parts)}")
            tokens.append(parts[0].replace("_", " "))
            tags.append(parts[3])
    if tokens:
        records.append({"tokens": tokens, "ner_tags": tags})
    return records


def _entity_stats(rows: list[dict]) -> dict:
    labels: Counter[str] = Counter()
    for row in rows:
        labels.update(e["label"] for e in row["entities"])
    return {
        "sentences": len(rows),
        "sentences_with_entities": sum(1 for r in rows if r["entities"]),
        "entities": {**dict(sorted(labels.items())), "total": sum(labels.values())},
    }


def _count_raw_labels(records: list[dict], key: str) -> dict:
    """Count raw (pre-mapping) entity labels so dropped labels stay visible in the stats."""
    counts: Counter[str] = Counter()
    for rec in records:
        if key == "ner_tags":
            prev = "O"
            for tag in rec["ner_tags"]:
                if tag != "O" and (tag.startswith("B-") or tag[2:] != prev[2:]):
                    counts[tag[2:]] += 1  # new entity: B-X, or I-X not continuing the previous X
                prev = tag
        else:
            for e in rec.get("label") or []:
                counts.update(e.get("labels", []))
    return dict(sorted(counts.items()))


def run_pap_ner_mode(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    if args.input_conll is not None:
        src, sha = args.input_conll, _sha256(args.input_conll)
    else:
        src, sha = _download(args.hf_repo, f"{args.split}_data.txt", args.revision, out_dir / "raw")
    records = read_pap_ner_conll(src)
    mapped = map_pap_ner_records(
        records,
        max_stratified=args.max_stratified,
        mt_sample_size=args.mt_sample_size,
        seed=args.seed,
    )
    for name, fname in (
        ("full_test", "pap_ner_test_full.jsonl"),
        ("subset_2000", "pap_ner_test_2000.jsonl"),
        ("mt_subset_200", "pap_ner_mt_200.jsonl"),
    ):
        write_jsonl(out_dir / fname, mapped[name])
    stats = {
        "source": {"hf_repo": args.hf_repo, "revision": args.revision, "file": src.name, "sha256": sha},
        "raw_entity_mentions_by_label": _count_raw_labels(records, "ner_tags"),
        "mapping": PAP_NER_LABEL_MAP,
        "splits": {name: _entity_stats(rows) for name, rows in mapped.items()},
        "notes": [
            "Only the first NER column is used; the second column holds nested B-ĐT tags, which are not mapped.",
            "procedure_id is synthetic (20 consecutive sentences per group): the corpus has no document boundaries.",
            "Text is the space-joined token sequence (VnCoreNLP '_' replaced by a space), not detokenized.",
            "Annotation scheme differs from the project guideline: VAN_BAN spans often keep a leading khoan/Dieu index "
            "and CO_QUAN spans often keep a leading title or are generic classes; most CO_QUAN spans are lowercase.",
            "full_test contains exact duplicate sentences (see duplicate_sentences); no deduplication is applied.",
        ],
        "duplicate_sentences": {
            "distinct_texts": len({r["text"] for r in mapped["full_test"]}),
            "repeated_rows": len(mapped["full_test"]) - len({r["text"] for r in mapped["full_test"]}),
        },
    }
    (out_dir / "pap_ner_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported PAP_NER test splits -> {out_dir}: {json.dumps({k: v['sentences'] for k, v in stats['splits'].items()})}")


def run_intlawner_mode(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    if args.input_jsonl is not None:
        src, sha = args.input_jsonl, _sha256(args.input_jsonl)
    else:
        src, sha = _download(args.hf_repo, f"gold_{args.split}.jsonl", args.revision, out_dir / "raw")
    records = read_jsonl(src)
    mapped = map_intlawner_records(records)
    count = write_jsonl(out_dir / "intlawner_test_mapped.jsonl", mapped)
    stats = {
        "source": {"hf_repo": args.hf_repo, "revision": args.revision, "file": src.name, "sha256": sha},
        "raw_entity_mentions_by_label": _count_raw_labels(records, "label"),
        "mapping": {k: v for k, v in INTLAWNER_DEFAULT_LABEL_MAP.items() if k.startswith("IL_")},
        "dropped_labels": {
            "IL_PROVISION": "article/paragraph references; the guideline excludes Dieu/khoan",
            "IL_CASE_CITATION": "judgments; the guideline excludes ban an",
            "IL_SOFT_LAW": "non-normative instruments; undecided, pending review",
            "IL_COURT_INSTR": "procedural rules (mostly 'the Rules of Court'); undecided, pending review",
        },
        "mapped": _entity_stats(mapped),
        "notes": [
            "IntLawNER has no agency labels: CO_QUAN is not measurable, and CO_QUAN predictions must be ignored, not counted as false positives.",
            "Some VAN_BAN spans are anaphoric short forms ('the Convention', 'the Charter'), which the guideline excludes.",
        ],
    }
    (out_dir / "intlawner_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {count} IntLawNER test records -> {out_dir / 'intlawner_test_mapped.jsonl'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_vlsp = subparsers.add_parser("vlsp-silver", help="Prepare leak-free VLSP silver candidates")
    p_vlsp.add_argument("--train-csv", type=Path, help="VLSP train CSV with vietnamese_markdown & english_markdown")
    p_vlsp.add_argument("--segments-jsonl", type=Path, help="Pre-segmented bilingual JSONL fallback")
    p_vlsp.add_argument(
        "--exclude-samples",
        type=Path,
        nargs="+",
        default=[
            Path("data/annotations/dev_sample_40.jsonl"),
            Path("data/annotations/test_sample_120.jsonl"),
        ],
    )
    p_vlsp.add_argument("--target-train", type=int, default=2000)
    p_vlsp.add_argument("--target-dev", type=int, default=200)
    p_vlsp.add_argument("--seed", type=int, default=20261213)
    p_vlsp.add_argument("--out-dir", type=Path, default=Path("outputs/v2/silver_candidates"))

    p_pap = subparsers.add_parser("pap-ner", help="Download/map PAP_NER official test split")
    p_pap.add_argument("--hf-repo", default="Leekien0108/PAP_NER")
    p_pap.add_argument("--split", default="test")
    p_pap.add_argument("--revision", default=PAP_NER_REVISION, help="HF dataset revision (commit sha)")
    p_pap.add_argument("--input-conll", type=Path, help="Optional local PAP_NER CoNLL file (skips download)")
    p_pap.add_argument("--max-stratified", type=int, default=2000)
    p_pap.add_argument("--mt-sample-size", type=int, default=200)
    p_pap.add_argument("--seed", type=int, default=20261213)
    p_pap.add_argument("--out-dir", type=Path, default=Path("outputs/v2/benchmarks/pap_ner"))

    p_int = subparsers.add_parser("intlawner", help="Download/map IntLawNER English test split")
    p_int.add_argument("--hf-repo", default="Geo14/IntLawNER")
    p_int.add_argument("--split", default="test")
    p_int.add_argument("--revision", default=INTLAWNER_REVISION, help="HF dataset revision (commit sha)")
    p_int.add_argument("--input-jsonl", type=Path, help="Optional local IntLawNER gold JSONL file (skips download)")
    p_int.add_argument("--out-dir", type=Path, default=Path("outputs/v2/benchmarks/intlawner"))

    args = parser.parse_args(argv)
    if args.mode == "vlsp-silver":
        run_vlsp_silver_mode(args)
    elif args.mode == "pap-ner":
        run_pap_ner_mode(args)
    elif args.mode == "intlawner":
        run_intlawner_mode(args)


if __name__ == "__main__":
    main()
