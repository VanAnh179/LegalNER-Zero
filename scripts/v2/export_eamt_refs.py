"""Export the VI->EN input of eval_eamt.py (M-ETA en_refs) from the bilingual labels (build_bilingual_labels.py).

One record per bead of the chosen splits: src = VI text, ref = human EN text, entities = every VI entity, with en_refs =
the EN phrases of its pairs whose status is trusted (default: both, vi2en, relinked, known_pair; en2vi-only pairs are
left out because their VI span is often cut short; team decision 17/12). The public test is evaluation-only.

  python scripts/v2/export_eamt_refs.py --in-dir outputs/v2/t50_bitext/bilingual_labels \
      --out outputs/v2/t50_bitext/eamt_refs/public_test_eamt.jsonl
  python scripts/v2/eval_eamt.py --input .../public_test_eamt.jsonl --hyp-file SYSTEM.jsonl --out report.json

The hypothesis file maps segment_id ("<sample_id>#<bead>") to the system output for that bead's VI text. A stats file
(<out>.stats.json) gives segment, entity and pair counts.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from legalner_zero.v2.bilingual_labels import EAMT_REF_STATUSES, eamt_records


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        path = path.with_name(path.name + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-dir", required=True, type=Path, help="folder with beads.jsonl[.gz]")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--splits", default="public_test", help="comma-separated: public_test, train")
    parser.add_argument("--statuses", default=",".join(EAMT_REF_STATUSES), help="pair statuses used as en_refs")
    args = parser.parse_args()

    splits = tuple(s for s in args.splits.split(",") if s)
    statuses = tuple(s for s in args.statuses.split(",") if s)
    records, counts = eamt_records(read_jsonl(args.in_dir / "beads.jsonl"), splits, statuses)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    kept = sum(v for k, v in counts.items() if k.startswith("pairs_kept:"))
    pairs = kept + sum(v for k, v in counts.items() if k.startswith("pairs_dropped:"))
    stats = {"splits": list(splits), "statuses": list(statuses), **dict(sorted(counts.items())),
             "pairs_kept_share": round(kept / pairs, 4) if pairs else None,
             "ref_coverage": round(counts["entities_with_refs"] / counts["entities"], 4) if counts["entities"] else None}
    args.out.with_name(args.out.stem + ".stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
