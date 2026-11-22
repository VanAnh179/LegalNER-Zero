"""Check paired NER prediction files against the target segment list.

Both prediction files must contain exactly the target segment IDs, in target
order, with spans that reproduce `text[start:end]`. Exit code 0 means every
check passed; exit code 1 prints the failures.
"""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys

LABELS = {"CO_QUAN", "VAN_BAN"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").split("\n") if line.strip()]


def check_predictions(name: str, rows: list[dict], targets: list[dict], threshold: float | None) -> list[str]:
    errors = []
    ids = [row.get("segment_id") for row in rows]
    expected = [row["segment_id"] for row in targets]
    if len(set(ids)) != len(ids):
        errors.append(f"{name}: duplicate segment_id")
    if set(ids) != set(expected):
        errors.append(
            f"{name}: segment_id mismatch, missing {sorted(set(expected) - set(ids))[:3]}, "
            f"extra {sorted(set(ids) - set(expected))[:3]}"
        )
    elif ids != expected:
        errors.append(f"{name}: segment_id order differs from the target file")

    text_of = {row["segment_id"]: row["text"] for row in targets}
    for row in rows:
        segment_id = row.get("segment_id")
        text = text_of.get(segment_id)
        if text is None:
            continue
        if row.get("text") != text:
            errors.append(f"{name}: {segment_id} text differs from the target text")
            continue
        spans = set()
        for entity in row.get("entities", []):
            start, end = entity.get("start"), entity.get("end")
            where = f"{name}: {segment_id} [{start}, {end})"
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                errors.append(f"{where} invalid range")
            elif text[start:end] != entity.get("text"):
                errors.append(f"{where} text[start:end] differs from entity text")
            if entity.get("label") not in LABELS:
                errors.append(f"{where} unknown label {entity.get('label')!r}")
            score = entity.get("score")
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 1:
                errors.append(f"{where} invalid score {score!r}")
            elif threshold is not None and score < threshold:
                errors.append(f"{where} score {score} is below threshold {threshold}")
            key = start, end, entity.get("label")
            if key in spans:
                errors.append(f"{where} repeated entity")
            spans.add(key)
    return errors


def check_summary(summary: dict, targets_path: Path, files: dict[str, list[dict]], threshold: float) -> list[str]:
    errors = []
    if summary.get("threshold") != threshold:
        errors.append(f"run_summary: threshold {summary.get('threshold')!r} != expected {threshold}")
    if summary.get("targets") != len(next(iter(files.values()))):
        errors.append("run_summary: targets does not match the prediction files")
    digest = hashlib.sha256(targets_path.read_bytes()).hexdigest()
    hashes = summary.get("input_hashes")
    if not isinstance(hashes, dict) or hashes.get("targets_sha256") != digest:
        errors.append("run_summary: targets_sha256 differs from the target file")
    for mode, rows in files.items():
        recorded = summary.get("modes", {}).get(mode, {})
        count = sum(len(row.get("entities") or []) for row in rows)
        if type(recorded.get("entity_count")) is not int or recorded["entity_count"] != count:
            errors.append(f"run_summary: mode {mode} entity_count {recorded.get('entity_count')!r} != {count} in file")
        seconds = recorded.get("inference_seconds")
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
            errors.append(f"run_summary: mode {mode} inference_seconds {seconds!r} is not a positive number")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, type=Path, help="dev_sample_40.jsonl")
    parser.add_argument("--run-dir", required=True, type=Path, help="Folder with predictions_a/b.jsonl and run_summary.json")
    parser.add_argument("--expected-count", type=int, default=40, help="Required number of target segments")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold the run must have used")
    args = parser.parse_args(argv)

    targets = read_jsonl(args.targets)
    if len(targets) != args.expected_count:
        print(f"{args.targets.name} has {len(targets)} segments, expected {args.expected_count}", file=sys.stderr)
        return 1
    summary = json.loads((args.run_dir / "run_summary.json").read_text(encoding="utf-8"))
    files = {mode: read_jsonl(args.run_dir / f"predictions_{mode.lower()}.jsonl") for mode in ("A", "B")}
    errors = []
    for mode, rows in files.items():
        errors += check_predictions(f"predictions_{mode.lower()}", rows, targets, args.threshold)
    errors += check_summary(summary, args.targets, files, args.threshold)

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    for mode, rows in files.items():
        print(f"{mode}: {len(rows)} segment_id, {sum(len(row['entities']) for row in rows)} entities, all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
