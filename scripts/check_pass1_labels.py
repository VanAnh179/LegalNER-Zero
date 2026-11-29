"""Check a first-pass NER label file against the sampled segments.

The label file has one row per sampled segment:
{"segment_id", "entities": [{"start", "end", "text", "label"}], "status",
"needs_decision", "note"}. Checks: the same segment IDs in the same order as the
sample, the expected number of segments per domain, spans that reproduce
`text[start:end]`, no overlaps, no stray edge characters, and consistent
`status`, `needs_decision` and `note` (a flagged row must be `pending_decision`
and carry a note, and the reverse; this is the T15 convention, the T04 dev
labels keep six flagged rows at `done` and fail it). With `--double`, the double-annotation
segments (`double_annotate` in the sample) live in their own file and `--labels`
must hold exactly the other segments. Exit code 0 means every check passed;
exit code 1 prints the failures.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

LABELS = ("CO_QUAN", "VAN_BAN")
STATUSES = {"done", "pending_decision"}
EDGE_CHARS = set(" \t\r\n,;.\"'()“”‘’")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").split("\n") if line.strip()]


def check_quota(sample: list[dict], per_domain: int | None) -> list[str]:
    if per_domain is None:
        return []
    domains = Counter(row["domain"] for row in sample)
    return [
        f"sample has {count} segments in {domain}, expected {per_domain}"
        for domain, count in sorted(domains.items())
        if count != per_domain
    ]


def check_labels(rows: list[dict], sample: list[dict], per_domain: int | None) -> list[str]:
    errors = check_quota(sample, per_domain)
    ids = [row.get("segment_id") for row in rows]
    expected = [row["segment_id"] for row in sample]
    if len(set(ids)) != len(ids):
        errors.append("duplicate segment_id")
    if set(ids) != set(expected):
        errors.append(f"segment_id mismatch, missing {sorted(set(expected) - set(ids))[:3]}, extra {sorted(set(ids) - set(expected))[:3]}")
    elif ids != expected:
        errors.append("segment_id order differs from the sample file")

    text_of = {row["segment_id"]: row["text"] for row in sample}
    for row in rows:
        segment_id = row.get("segment_id")
        text = text_of.get(segment_id)
        if text is None:
            continue
        if row.get("status") not in STATUSES:
            errors.append(f"{segment_id}: unknown status {row.get('status')!r}")
        flagged = row.get("needs_decision")
        if not isinstance(flagged, bool):
            errors.append(f"{segment_id}: needs_decision must be a boolean")
        else:
            if row.get("status") == "pending_decision" and not flagged:
                errors.append(f"{segment_id}: pending_decision requires needs_decision")
            if flagged and row.get("status") != "pending_decision":
                errors.append(f"{segment_id}: needs_decision requires status pending_decision")
            if flagged and not str(row.get("note", "")).strip():
                errors.append(f"{segment_id}: needs_decision requires a note")
        entities = row.get("entities")
        if not isinstance(entities, list):
            errors.append(f"{segment_id}: entities must be a list")
            continue
        taken = []
        for entity in entities:
            if not isinstance(entity, dict):
                errors.append(f"{segment_id}: entity must be an object, got {entity!r}")
                continue
            start, end = entity.get("start"), entity.get("end")
            where = f"{segment_id} [{start}, {end})"
            if entity.get("label") not in LABELS:
                errors.append(f"{where}: unknown label {entity.get('label')!r}")
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                errors.append(f"{where}: invalid range")
                continue
            if text[start:end] != entity.get("text"):
                errors.append(f"{where}: text[start:end] differs from entity text")
            if text[start] in EDGE_CHARS or text[end - 1] in EDGE_CHARS:
                errors.append(f"{where}: edge character in {text[start:end]!r}")
            for other_start, other_end in taken:
                if start < other_end and other_start < end:
                    errors.append(f"{where}: overlaps [{other_start}, {other_end})")
            taken.append((start, end))
    return errors


def summarize(rows: list[dict], sample: list[dict]) -> list[str]:
    domain_of = {row["segment_id"]: row["domain"] for row in sample}
    entities, segments, empty = Counter(), Counter(), Counter()
    flagged = Counter()
    for row in rows:
        # Malformed rows are reported by check_labels; count what can be counted.
        domain = domain_of.get(row.get("segment_id"), "?")
        row_entities = row.get("entities")
        row_entities = [e for e in row_entities if isinstance(e, dict)] if isinstance(row_entities, list) else []
        segments[domain] += 1
        empty[domain] += not row_entities
        flagged[domain] += bool(row.get("needs_decision"))
        for entity in row_entities:
            entities[domain, entity.get("label")] += 1
    lines = []
    for domain in sorted(segments):
        counts = ", ".join(f"{label} {entities[domain, label]}" for label in LABELS)
        lines.append(f"{domain}: {segments[domain]} segments, {counts}, empty {empty[domain]}, needs_decision {flagged[domain]}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--double", type=Path, help="separate label file for the double-annotation segments")
    parser.add_argument("--sample", type=Path, default=Path("data/annotations/test_sample_120.jsonl"))
    parser.add_argument("--per-domain", type=int, default=60, help="expected segments per domain; 0 disables the check")
    args = parser.parse_args()

    sample = read_jsonl(args.sample)
    if args.double:
        parts = [
            (args.labels, [segment for segment in sample if not segment.get("double_annotate")]),
            (args.double, [segment for segment in sample if segment.get("double_annotate")]),
        ]
        errors = check_quota(sample, args.per_domain or None)
        per_domain = None
    else:
        parts = [(args.labels, sample)]
        errors = []
        per_domain = args.per_domain or None
    for path, expected in parts:
        rows = read_jsonl(path)
        errors += [f"{path.name}: {error}" for error in check_labels(rows, expected, per_domain)]
        for line in summarize(rows, sample):
            print(f"{path.name} | {line}")
    if errors:
        print(f"FAILED: {len(errors)} problem(s)")
        for error in errors:
            print(f"  {error}")
        return 1
    print("OK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
