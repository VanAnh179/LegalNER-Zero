"""Add structural context (heading, before, after) to silver_dev for the GLiNER context ablation.

The silver segments are re-segmented from the VLSP train CSV with the same splitter that produced them
(segment_document_v2). A target keeps its own heading; `before`/`after` are the nearest complete sentence of the
previous/next segment in the same section, as in the v1 A/B experiment (ner_context.edge_sentence). Text, offsets and
entities are copied unchanged, and every target must match its re-segmented source exactly.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from legalner_zero.ner_context import CONTEXT_KINDS, edge_sentence
from legalner_zero.v2.gliner_training import verify_not_human_eval_split
from legalner_zero.v2.structure_v2 import segment_document_v2


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _neighbor(target: dict, other: dict, *, first: bool) -> str:
    if (
        other["section_id"] != target["section_id"]
        or other["heading"] != target["heading"]
        or other["kind"] not in CONTEXT_KINDS
    ):
        return ""
    return edge_sentence(other["text"], first=first)


def build_context_rows(rows: list[dict], documents: dict[str, list[dict]]) -> tuple[list[dict], dict]:
    by_id: dict[str, tuple[list[dict], int]] = {}
    for segments in documents.values():
        segments.sort(key=lambda seg: seg["start"])
        for index, seg in enumerate(segments):
            by_id[seg["segment_id"]] = (segments, index)

    out: list[dict] = []
    counts: Counter[str] = Counter()
    for row in rows:
        if row["segment_id"] not in by_id:
            raise ValueError(f"{row['segment_id']} not found in the re-segmented source")
        segments, index = by_id[row["segment_id"]]
        source = segments[index]
        if source["text"] != row["text"] or source.get("heading", "") != row.get("heading", ""):
            raise ValueError(f"{row['segment_id']} differs from its re-segmented source")
        before = after = ""
        if source["kind"] in CONTEXT_KINDS:
            if index > 0:
                before = _neighbor(source, segments[index - 1], first=False)
            if index + 1 < len(segments):
                after = _neighbor(source, segments[index + 1], first=True)
        enriched = dict(row)
        enriched["section_id"] = source["section_id"]
        enriched["kind"] = source["kind"]
        enriched["before"] = before
        enriched["after"] = after
        out.append(enriched)
        counts["heading"] += bool(row.get("heading", "").strip())
        counts["before"] += bool(before)
        counts["after"] += bool(after)
        counts["any_context"] += bool(row.get("heading", "").strip() or before or after)
    stats = {"segments": len(out), **{f"with_{k}": v for k, v in sorted(counts.items())}}
    return out, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-dev", required=True, type=Path)
    parser.add_argument("--train-csv", required=True, type=Path, help="VLSP en-vi-train.csv (source of silver)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.silver_dev)
    verify_not_human_eval_split(args.silver_dev, rows)
    wanted = {row["sample_id"] for row in rows}

    csv.field_size_limit(100_000_000)
    documents: dict[str, list[dict]] = defaultdict(list)
    with args.train_csv.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            if record["sample_id"] in wanted:
                documents[record["sample_id"]] = segment_document_v2(
                    record["vietnamese_markdown"],
                    sample_id=record["sample_id"],
                    domain=record["category"],
                    split="train_unlabeled",
                )
    missing = wanted - set(documents)
    if missing:
        raise ValueError(f"Documents missing from {args.train_csv.name}: {sorted(missing)[:5]}")

    out_rows, stats = build_context_rows(rows, documents)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["input_sha256"] = {"silver_dev": _sha256(args.silver_dev), "train_csv": _sha256(args.train_csv)}
    stats["output_sha256"] = _sha256(args.out)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
