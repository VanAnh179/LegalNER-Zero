"""Re-pair repeated names and known train pairs in an existing build_bilingual_labels output (no GPU, no models).

The first pass links every copy of a repeated name to its first occurrence; relink_bead pairs the copies by position and
adds train pairs accepted often enough (known_pairs) when both names are labeled in the bead and still unmatched.
build_bilingual_labels.py runs the same step itself; this script applies it to a run made before that.

  python scripts/v2/relink_bilingual_labels.py --in-dir RUN/bilingual_labels --out-dir OUT
writes beads.jsonl, pairs_unique.jsonl and stats.json (with a `relink` section) to OUT and copies the private test file.
With --train-csv and --public-csv, an entity the step adds gets document offsets (doc_start, doc_end) too.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import json
from pathlib import Path
import shutil

from legalner_zero.v2.bilingual_labels import collapsed_offsets, known_pairs, relink_bead, summarize

COLUMNS = {"vi": "vietnamese_markdown", "en": "english_markdown"}


def open_text(path: Path):
    if path.exists():
        return path.open(encoding="utf-8")
    gz = path.with_name(path.name + ".gz")
    return gzip.open(gz, "rt", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    with open_text(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_documents(paths: list[Path]) -> dict[str, dict]:
    csv.field_size_limit(2**31 - 1)
    docs: dict[str, dict] = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            docs.update({r["sample_id"]: r for r in csv.DictReader(handle)})
    return docs


def bead_doc_span(rec: dict, docs: dict[str, dict], misses: list[int]):
    """doc_span for relink_bead: the bead's document range collapsed the way bead texts are; None when that does not
    give the bead text back (then the new entity has no document offsets)."""
    maps: dict[str, list[int] | None] = {}

    def span(side: str, start: int, end: int):
        if side not in maps:
            doc = docs.get(rec["sample_id"], {}).get(COLUMNS[side])
            lo, hi = rec[f"{side}_start"], rec[f"{side}_end"]
            ok = doc is not None and re.sub(r"\s+", " ", doc[lo:hi]).strip() == rec[f"{side}_text"]
            maps[side] = collapsed_offsets(doc, lo, hi) if ok else None
        cmap = maps[side]
        if cmap is None:
            misses[0] += 1
            return None, None
        return cmap[start], cmap[max(start, end - 1)] + 1

    return span


def relink_records(records: list[dict], first_pairs: list[dict], min_count: int, min_docs: int, min_both: int,
                   docs: dict[str, dict] | None = None) -> dict:
    known = known_pairs(first_pairs, min_count, min_docs, min_both) if min_count > 0 else {}
    changed = beads = 0
    misses = [0]
    for r in records:
        n = relink_bead(r, known, bead_doc_span(r, docs, misses) if docs else None)
        changed += n
        beads += bool(n)
    return {"known_vi_names": len(known), "known_pairs": sum(map(len, known.values())),
            "min_count": min_count, "min_docs": min_docs, "min_both": min_both,
            "links_changed": changed, "beads_changed": beads, "new_entities_without_doc_offsets": misses[0]}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--known-min-count", type=int, default=5, help="0 turns the known-pair table off")
    parser.add_argument("--known-min-docs", type=int, default=3)
    parser.add_argument("--known-min-both", type=int, default=1)
    parser.add_argument("--train-csv", type=Path, help="en-vi-train.csv (document offsets of added entities)")
    parser.add_argument("--public-csv", type=Path, help="en-vi-public_test.csv")
    args = parser.parse_args(argv)
    if args.in_dir.resolve() == args.out_dir.resolve():
        parser.error("--out-dir must differ from --in-dir")

    records = read_jsonl(args.in_dir / "beads.jsonl")
    first_pairs = read_jsonl(args.in_dir / "pairs_unique.jsonl")
    with open_text(args.in_dir / "stats.json") as fh:
        stats = json.load(fh)
    docs = read_documents([p for p in (args.train_csv, args.public_csv) if p])
    stats["relink"] = relink_records(records, first_pairs, args.known_min_count, args.known_min_docs,
                                     args.known_min_both, docs)
    unique, status_counts, entity_counts = summarize(records)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "beads.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "pairs_unique.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for p in unique:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    for name in ("private_test_entities.jsonl", "private_test_entities.jsonl.gz"):
        if (args.in_dir / name).exists():
            shutil.copyfile(args.in_dir / name, args.out_dir / name)

    private = {k: v for k, v in stats["entities"].items() if k.startswith("private_test")}
    stats["first_pass"] = {"pairs_by_status": stats["pairs_by_status"], "unique_train_pairs": stats["unique_train_pairs"]}
    stats["pairs_by_status"] = {" | ".join(k): v for k, v in sorted(status_counts.items())}
    stats["entities"] = {**private, **{" | ".join(k): v for k, v in sorted(entity_counts.items())}}
    stats["unique_train_pairs"] = len(unique)
    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats["relink"], ensure_ascii=False))
    return stats


if __name__ == "__main__":
    main()
