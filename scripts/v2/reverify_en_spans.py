"""Re-apply verify_pair to stored span results (after a rule change) without re-running NER or the LLM.

Only the verdict changes: the located phrase and its similarity are kept. NER results below --min-similarity keep
"low_similarity". With --combine-as, each row also gets that field: the first of --fields (in order) that found a
verified phrase, with "method" naming it (T50: ner, then llm as fallback).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from legalner_zero.v2.en_span_finder import verify_pair  # noqa: E402


KEEP_REASONS = ("closer_to_other_entity",)


def reverify(row: dict, field: str, min_similarity: float) -> dict:
    result = dict(row.get(field) or {})
    if result.get("status") not in ("found", "rejected") or not result.get("en"):
        return result
    reasons = verify_pair(row["vi"], row["label"], result["en"])
    # The contrast verdict needs the embeddings: keep it from the run that made it.
    reasons += [r for r in result.get("reasons", []) if r in KEEP_REASONS and r not in reasons]
    sim = result.get("similarity")
    if sim is not None and sim < min_similarity:
        reasons = ["low_similarity", *reasons]
    result["reasons"] = reasons
    result["status"] = "rejected" if reasons else "found"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--fields", nargs="+", required=True, help="ner llm (order = trust for --combine-as)")
    parser.add_argument("--combine-as", help="name of a combined field, e.g. combined")
    parser.add_argument("--min-similarity", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.input.open(encoding="utf-8")]
    out = []
    for row in rows:
        row = {**row, **{f: reverify(row, f, args.min_similarity) for f in args.fields}}
        if args.combine_as:
            pick = next((f for f in args.fields if row[f].get("status") == "found"), None)
            row[args.combine_as] = {**row[pick or args.fields[0]], "method": pick or "none"}
        out.append(row)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    for f in args.fields + ([args.combine_as] if args.combine_as else []):
        print(f, dict(Counter(r[f].get("status") for r in out)))
        print("  ", dict(Counter(x for r in out for x in r[f].get("reasons", [])).most_common()))
    if args.combine_as:
        print("method", dict(Counter(r[args.combine_as]["method"] for r in out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
