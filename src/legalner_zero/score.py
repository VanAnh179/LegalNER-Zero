"""Exact-match precision, recall and F1 per entity label.

A prediction is correct only when its segment, start, end and label all equal a
gold entity. Both files are JSONL with one segment per line:
{"segment_id": "...", "entities": [{"start": 0, "end": 5, "label": "CO_QUAN"}]}
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

LABELS = ("CO_QUAN", "VAN_BAN")


def read_entities(path: Path) -> dict[str, set[tuple[int, int, str]]]:
    """Read a JSONL file into {segment_id: {(start, end, label), ...}}."""
    segments = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            where = f"{path.name}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{where}: invalid JSON ({error.msg})") from error
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a JSON object")
            segment_id, entities = row.get("segment_id"), row.get("entities")
            if not isinstance(segment_id, str) or not segment_id.strip():
                raise ValueError(f"{where}: segment_id must be a non-empty string")
            if not isinstance(entities, list):
                raise ValueError(f"{where}: entities must be a JSON array in {segment_id}")
            if segment_id in segments:
                raise ValueError(f"{where}: duplicate segment_id {segment_id}")
            spans = set()
            for entity in entities:
                if not isinstance(entity, dict):
                    raise ValueError(f"{where}: each entity must be a JSON object in {segment_id}")
                start, end, label = entity.get("start"), entity.get("end"), entity.get("label")
                if label not in LABELS:
                    raise ValueError(f"{where}: unknown label {label!r} in {segment_id}")
                valid_range = isinstance(start, int) and isinstance(end, int) and 0 <= start < end
                if isinstance(start, bool) or isinstance(end, bool) or not valid_range:
                    raise ValueError(f"{where}: bad range [{start}, {end}) in {segment_id}")
                spans.add((start, end, label))
            segments[segment_id] = spans
    return segments


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score(gold: dict, pred: dict) -> dict[str, dict]:
    """Count exact matches per label.

    Every gold segment must appear in pred (an empty set means "no entities")
    and pred must not contain other segments, so a missing run cannot pass as
    a zero-recall result or be silently ignored.
    """
    missing, extra = sorted(gold.keys() - pred.keys()), sorted(pred.keys() - gold.keys())
    if missing or extra:
        raise ValueError(f"segment_id mismatch: missing in pred {missing[:3]}, not in gold {extra[:3]}")

    counts = {label: Counter() for label in LABELS}
    for segment_id, gold_spans in gold.items():
        pred_spans = pred[segment_id]
        for start, end, label in pred_spans & gold_spans:
            counts[label]["tp"] += 1
        for start, end, label in pred_spans - gold_spans:
            counts[label]["fp"] += 1
        for start, end, label in gold_spans - pred_spans:
            counts[label]["fn"] += 1

    results = {}
    for label, count in counts.items():
        tp, fp, fn = count["tp"], count["fp"], count["fn"]
        results[label] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
    return results


def format_table(results: dict[str, dict]) -> str:
    def cell(value):
        return "n/a" if value is None else f"{value:.4f}"

    lines = [f"{'label':<10}{'TP':>5}{'FP':>5}{'FN':>5}{'precision':>11}{'recall':>9}{'F1':>9}"]
    for label, row in results.items():
        lines.append(
            f"{label:<10}{row['tp']:>5}{row['fp']:>5}{row['fn']:>5}"
            f"{cell(row['precision']):>11}{cell(row['recall']):>9}{cell(row['f1']):>9}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exact-match precision, recall and F1 per label.")
    parser.add_argument("--gold", type=Path, required=True, help="JSONL of reviewed labels")
    parser.add_argument("--pred", type=Path, required=True, help="JSONL of predictions, same format")
    args = parser.parse_args(argv)
    try:
        results = score(read_entities(args.gold), read_entities(args.pred))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(format_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
