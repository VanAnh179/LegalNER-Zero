"""Prepare leak-free VLSP silver candidates and external legal benchmark splits (PAP_NER, IntLawNER)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

from legalner_zero.v2.data_prep import (
    map_intlawner_records,
    map_pap_ner_records,
    prepare_silver_candidates,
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
    out_dir: Path = args.out_dir
    n_train = write_jsonl(out_dir / "silver_train_candidates.jsonl", silver_train)
    n_dev = write_jsonl(out_dir / "silver_dev_candidates.jsonl", silver_dev)
    (out_dir / "prep_stats.json").write_text(
        json.dumps({"stats": stats, "silver_train": n_train, "silver_dev": n_dev}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Prepared {n_train} silver_train and {n_dev} silver_dev candidates -> {out_dir}")


def _load_records_from_hf_or_file(hf_repo: str | None, split: str, input_jsonl: Path | None) -> list[dict]:
    if input_jsonl is not None:
        return read_jsonl(input_jsonl)
    if not hf_repo:
        raise ValueError("Provide --input-jsonl or --hf-repo")
    from datasets import load_dataset  # Lazy import so unit tests run without datasets installed.

    ds = load_dataset(hf_repo, split=split)
    label_names = None
    if hasattr(ds.features.get("ner_tags"), "feature") and hasattr(ds.features["ner_tags"].feature, "names"):
        label_names = ds.features["ner_tags"].feature.names

    records: list[dict] = []
    for row in ds:
        item = dict(row)
        if label_names and "ner_tags" in item and item["ner_tags"] and isinstance(item["ner_tags"][0], int):
            item["ner_tags"] = [label_names[i] for i in item["ner_tags"]]
        records.append(item)
    return records


def run_pap_ner_mode(args: argparse.Namespace) -> None:
    records = _load_records_from_hf_or_file(args.hf_repo, args.split, args.input_jsonl)
    mapped = map_pap_ner_records(
        records,
        max_stratified=args.max_stratified,
        mt_sample_size=args.mt_sample_size,
        seed=args.seed,
    )
    out_dir: Path = args.out_dir
    counts = {
        "full_test": write_jsonl(out_dir / "pap_ner_test_full.jsonl", mapped["full_test"]),
        "subset_2000": write_jsonl(out_dir / "pap_ner_test_2000.jsonl", mapped["subset_2000"]),
        "mt_subset_200": write_jsonl(out_dir / "pap_ner_mt_200.jsonl", mapped["mt_subset_200"]),
    }
    (out_dir / "pap_ner_stats.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(f"Exported PAP_NER test splits -> {out_dir}: {counts}")


def run_intlawner_mode(args: argparse.Namespace) -> None:
    records = _load_records_from_hf_or_file(args.hf_repo, args.split, args.input_jsonl)
    mapped = map_intlawner_records(records)
    out_dir: Path = args.out_dir
    count = write_jsonl(out_dir / "intlawner_test_mapped.jsonl", mapped)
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
    p_pap.add_argument("--input-jsonl", type=Path, help="Optional local PAP_NER JSONL file")
    p_pap.add_argument("--max-stratified", type=int, default=2000)
    p_pap.add_argument("--mt-sample-size", type=int, default=200)
    p_pap.add_argument("--seed", type=int, default=20261213)
    p_pap.add_argument("--out-dir", type=Path, default=Path("outputs/v2/benchmarks/pap_ner"))

    p_int = subparsers.add_parser("intlawner", help="Download/map IntLawNER English test split")
    p_int.add_argument("--hf-repo", default="Geo14/IntLawNER")
    p_int.add_argument("--split", default="test")
    p_int.add_argument("--input-jsonl", type=Path, help="Optional local IntLawNER JSONL file")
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
