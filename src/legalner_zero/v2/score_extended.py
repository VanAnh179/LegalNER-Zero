"""Extended scorer for Stage 2: exact F1 (same as score.py), Span-IoU F1, error breakdown, paired bootstrap.

Input files use the score.py format, one segment per line:
{"segment_id": "...", "entities": [{"start": 0, "end": 5, "label": "CO_QUAN"}]}

- Exact: identical to legalner_zero.score (same reader, same counts).
- Span-IoU: a prediction matches a gold span of the same label in the same segment when
  character IoU >= threshold (default 0.5); one-to-one, highest IoU first.
- Error breakdown (exact matching): FP "sai hẳn" (no overlapping gold span of the same label),
  FP "sai ranh giới" (overlaps a gold span of the same label but not exactly), FN "không đoán"
  (no overlapping prediction of the same label). FN that a boundary FP overlaps is reported as
  fn_boundary so FP and FN still add up to the exact counts.
- Paired bootstrap: resample segments with replacement, the same resample for both systems,
  percentile 95% CI for each system and for the difference B - A.

Only the Python standard library is used, like score.py.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

from legalner_zero.score import LABELS, read_entities, score as exact_score

Span = tuple[int, int, str]


def iou(a: Span, b: Span) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    return inter / (max(a[1], b[1]) - min(a[0], b[0]))


def iou_matches(gold: set[Span], pred: set[Span], threshold: float) -> list[tuple[Span, Span]]:
    """One-to-one same-label matches with IoU >= threshold, highest IoU first (ties: leftmost)."""
    pairs = sorted(
        ((iou(g, p), g, p) for g in gold for p in pred if g[2] == p[2]),
        key=lambda item: (-item[0], item[1][0], item[2][0], item[1][1], item[2][1]),
    )
    used_gold, used_pred, matches = set(), set(), []
    for value, g, p in pairs:
        if value < threshold or value == 0.0:
            break
        if g in used_gold or p in used_pred:
            continue
        used_gold.add(g)
        used_pred.add(p)
        matches.append((g, p))
    return matches


def _overlaps(a: Span, b: Span) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def segment_counts(gold: set[Span], pred: set[Span], threshold: float) -> dict[str, Counter]:
    """Per-label counts for one segment: exact tp/fp/fn, iou_tp, n_gold, n_pred and error types."""
    counts = {label: Counter() for label in LABELS}
    for _, _, label in gold:
        counts[label]["n_gold"] += 1
    for _, _, label in pred:
        counts[label]["n_pred"] += 1
    exact = gold & pred
    for span in exact:
        counts[span[2]]["tp"] += 1
    for span in pred - exact:
        label = span[2]
        counts[label]["fp"] += 1
        if any(g[2] == label and _overlaps(g, span) for g in gold - exact):
            counts[label]["fp_boundary"] += 1
        else:
            counts[label]["fp_spurious"] += 1
            if any(g[2] != label and _overlaps(g, span) for g in gold):
                counts[label]["fp_spurious_wrong_label"] += 1
    for span in gold - exact:
        label = span[2]
        counts[label]["fn"] += 1
        if any(p[2] == label and _overlaps(p, span) for p in pred - exact):
            counts[label]["fn_boundary"] += 1
        else:
            counts[label]["fn_missed"] += 1
    for g, _ in iou_matches(gold, pred, threshold):
        counts[g[2]]["iou_tp"] += 1
    return counts


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def summarize(counts: dict[str, Counter]) -> dict:
    """P/R/F1 for exact and IoU matching per label and micro over both labels, plus error types."""

    def block(c: Counter) -> dict:
        tp, fp, fn, itp = c["tp"], c["fp"], c["fn"], c["iou_tp"]
        n_gold, n_pred = c["n_gold"], c["n_pred"]
        return {
            "n_gold": n_gold,
            "n_pred": n_pred,
            "exact": {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            },
            "iou": {
                "tp": itp, "fp": n_pred - itp, "fn": n_gold - itp,
                "precision": _ratio(itp, n_pred), "recall": _ratio(itp, n_gold), "f1": _ratio(2 * itp, n_pred + n_gold),
            },
            "errors": {
                "fp_spurious": c["fp_spurious"],
                "fp_spurious_wrong_label": c["fp_spurious_wrong_label"],
                "fp_boundary": c["fp_boundary"],
                "fn_missed": c["fn_missed"],
                "fn_boundary": c["fn_boundary"],
            },
        }

    total = Counter()
    for label in LABELS:
        total.update(counts[label])
    return {**{label: block(counts[label]) for label in LABELS}, "micro": block(total)}


def corpus_counts(gold: dict, pred: dict, threshold: float) -> dict[str, dict[str, Counter]]:
    missing, extra = sorted(gold.keys() - pred.keys()), sorted(pred.keys() - gold.keys())
    if missing or extra:
        raise ValueError(f"segment_id mismatch: missing in pred {missing[:3]}, not in gold {extra[:3]}")
    return {sid: segment_counts(gold[sid], pred[sid], threshold) for sid in gold}


def total_counts(per_segment: dict[str, dict[str, Counter]], segment_ids) -> dict[str, Counter]:
    totals = {label: Counter() for label in LABELS}
    for sid in segment_ids:
        for label in LABELS:
            totals[label].update(per_segment[sid][label])
    return totals


def score_extended(gold: dict, pred: dict, threshold: float = 0.5) -> dict:
    per_segment = corpus_counts(gold, pred, threshold)
    result = summarize(total_counts(per_segment, gold))
    # Exact numbers must stay identical to score.py.
    reference = exact_score(gold, pred)
    for label in LABELS:
        mine = result[label]["exact"]
        if (mine["tp"], mine["fp"], mine["fn"]) != tuple(reference[label][k] for k in ("tp", "fp", "fn")):
            raise AssertionError(f"exact counts differ from score.py for {label}")
    return result


# Metrics resampled by the bootstrap: name -> (label or "micro", "exact" or "iou").
BOOTSTRAP_METRICS = {
    "exact_micro_f1": ("micro", "exact"),
    "iou_micro_f1": ("micro", "iou"),
    "exact_CO_QUAN_f1": ("CO_QUAN", "exact"),
    "exact_VAN_BAN_f1": ("VAN_BAN", "exact"),
}


def _f1_vectors(per_segment: dict[str, dict[str, Counter]], order: list[str]) -> dict[str, list[tuple[int, int]]]:
    """For each metric, per segment (2*tp, 2*tp + fp + fn) so a resample only needs sums."""
    vectors = {}
    for name, (scope, kind) in BOOTSTRAP_METRICS.items():
        rows = []
        for sid in order:
            labels = LABELS if scope == "micro" else (scope,)
            c = Counter()
            for label in labels:
                c.update(per_segment[sid][label])
            if kind == "exact":
                rows.append((2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]))
            else:
                rows.append((2 * c["iou_tp"], c["n_pred"] + c["n_gold"]))
        vectors[name] = rows
    return vectors


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not sorted_values:
        raise ValueError("no values")
    position = (len(sorted_values) - 1) * q
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def paired_bootstrap(
    gold: dict,
    pred_a: dict,
    pred_b: dict | None = None,
    *,
    threshold: float = 0.5,
    n_resamples: int = 1000,
    seed: int = 20261215,
    alpha: float = 0.05,
) -> dict:
    """Percentile CI per metric for A (and B, and B - A on the same resamples)."""
    order = sorted(gold)
    systems = {"A": _f1_vectors(corpus_counts(gold, pred_a, threshold), order)}
    if pred_b is not None:
        systems["B"] = _f1_vectors(corpus_counts(gold, pred_b, threshold), order)
    rng = random.Random(seed)
    n = len(order)
    draws = {name: {sys_name: [] for sys_name in systems} for name in BOOTSTRAP_METRICS}
    deltas = {name: [] for name in BOOTSTRAP_METRICS}
    undefined = Counter()
    for _ in range(n_resamples):
        sample = [rng.randrange(n) for _ in range(n)]
        for name in BOOTSTRAP_METRICS:
            values = {}
            for sys_name, vectors in systems.items():
                rows = vectors[name]
                num = sum(rows[i][0] for i in sample)
                den = sum(rows[i][1] for i in sample)
                values[sys_name] = num / den if den else None
            if any(v is None for v in values.values()):
                undefined[name] += 1
                continue
            for sys_name, value in values.items():
                draws[name][sys_name].append(value)
            if "B" in values:
                deltas[name].append(values["B"] - values["A"])

    def ci(values: list[float]) -> dict | None:
        if not values:
            return None
        ordered = sorted(values)
        return {"low": _percentile(ordered, alpha / 2), "high": _percentile(ordered, 1 - alpha / 2)}

    out = {"n_segments": n, "n_resamples": n_resamples, "seed": seed, "confidence": 1 - alpha, "metrics": {}}
    for name in BOOTSTRAP_METRICS:
        entry = {sys_name: ci(values) for sys_name, values in draws[name].items()}
        if pred_b is not None:
            entry["B_minus_A"] = ci(deltas[name])
            # Share of resamples where B is not better than A (one-sided bootstrap p-value).
            entry["p_B_not_better"] = (
                sum(d <= 0 for d in deltas[name]) / len(deltas[name]) if deltas[name] else None
            )
        entry["undefined_resamples"] = undefined[name]
        out["metrics"][name] = entry
    return out


def check_file(path: Path, *, require_text: bool = True) -> dict:
    """Validate a gold/prediction JSONL for the scorers: score.py rules, offsets inside the text,
    `text` slices equal to the entity `text`, and no overlapping spans."""
    spans = read_entities(path)  # raises on score.py format errors
    problems = Counter()
    examples: list[str] = []
    rows = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            text = row.get("text")
            ents = sorted(row["entities"], key=lambda e: (e["start"], e["end"]))
            if text is None:
                if require_text:
                    problems["missing_text"] += 1
                continue
            for i, e in enumerate(ents):
                if e["end"] > len(text):
                    problems["offset_past_text"] += 1
                    examples.append(f"{row['segment_id']} [{e['start']},{e['end']}) past text")
                elif "text" in e and text[e["start"]:e["end"]] != e["text"]:
                    problems["slice_mismatch"] += 1
                    examples.append(f"{row['segment_id']} [{e['start']},{e['end']}) {e['text']!r}")
                if i and e["start"] < ents[i - 1]["end"]:
                    problems["overlap"] += 1
                    examples.append(f"{row['segment_id']} overlap at {e['start']}")
            if len(ents) != len(spans[row["segment_id"]]):
                problems["duplicate_span"] += 1
    by_label = Counter(label for segment in spans.values() for _, _, label in segment)
    return {
        "file": path.name,
        "segments": rows,
        "segments_with_entities": sum(bool(s) for s in spans.values()),
        "entities": dict(by_label),
        "problems": dict(problems),
        "examples": examples[:5],
    }


def restrict_labels(spans: dict[str, set[Span]], labels: tuple[str, ...]) -> dict[str, set[Span]]:
    """Keep only `labels` on both sides, e.g. VAN_BAN on IntLawNER, which has no agency labels:
    a CO_QUAN prediction there must be ignored, not counted as a false positive."""
    return {sid: {s for s in segment if s[2] in labels} for sid, segment in spans.items()}


def _cell(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def format_report(result: dict, threshold: float) -> str:
    lines = [f"{'label':<9}{'match':<7}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>9}{'R':>9}{'F1':>9}"]
    for label in (*LABELS, "micro"):
        for kind in ("exact", "iou"):
            m = result[label][kind]
            name = "exact" if kind == "exact" else f"IoU{threshold:g}"
            lines.append(
                f"{label:<9}{name:<7}{m['tp']:>6}{m['fp']:>6}{m['fn']:>6}"
                f"{_cell(m['precision']):>9}{_cell(m['recall']):>9}{_cell(m['f1']):>9}"
            )
    e = result["micro"]["errors"]
    lines.append(
        f"errors (exact): FP sai hẳn={e['fp_spurious']} (sai nhãn {e['fp_spurious_wrong_label']}), "
        f"FP sai ranh giới={e['fp_boundary']}, FN không đoán={e['fn_missed']}, FN do lệch biên={e['fn_boundary']}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gold", type=Path, help="JSONL of reviewed or silver labels")
    parser.add_argument("--pred", type=Path, help="JSONL of predictions of system A")
    parser.add_argument("--pred-b", type=Path, help="Optional system B for the paired bootstrap")
    parser.add_argument("--iou", type=float, default=0.5, help="Span-IoU threshold (default 0.5)")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Resamples; 0 to skip")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--json-out", type=Path, help="Write the full result as JSON")
    parser.add_argument(
        "--labels", nargs="+", choices=LABELS, default=list(LABELS),
        help="Score only these labels on both sides (IntLawNER: --labels VAN_BAN)",
    )
    parser.add_argument("--check", type=Path, nargs="+", help="Only validate these JSONL files and exit")
    args = parser.parse_args(argv)
    try:
        if args.check:
            reports = [check_file(path) for path in args.check]
            print(json.dumps(reports, ensure_ascii=False, indent=2))
            return 1 if any(r["problems"] for r in reports) else 0
        if not (args.gold and args.pred):
            parser.error("--gold and --pred are required unless --check is given")
        if not 0 < args.iou <= 1:
            parser.error("--iou must be in (0, 1]")
        labels = tuple(args.labels)
        gold = restrict_labels(read_entities(args.gold), labels)
        pred_a = restrict_labels(read_entities(args.pred), labels)
        pred_b = restrict_labels(read_entities(args.pred_b), labels) if args.pred_b else None
        output = {"iou_threshold": args.iou, "labels": list(labels), "A": score_extended(gold, pred_a, args.iou)}
        print(f"== A: {args.pred.name}\n" + format_report(output["A"], args.iou))
        if pred_b is not None:
            output["B"] = score_extended(gold, pred_b, args.iou)
            print(f"\n== B: {args.pred_b.name}\n" + format_report(output["B"], args.iou))
        if args.bootstrap > 0:
            output["bootstrap"] = paired_bootstrap(
                gold, pred_a, pred_b, threshold=args.iou, n_resamples=args.bootstrap, seed=args.seed
            )
            print(f"\nBootstrap {args.bootstrap} lần, seed {args.seed}, CI 95% (percentile):")
            for name, entry in output["bootstrap"]["metrics"].items():
                parts = [f"{k}=[{v['low']:.4f}, {v['high']:.4f}]" for k, v in entry.items() if isinstance(v, dict)]
                if entry.get("p_B_not_better") is not None:
                    parts.append(f"p(B<=A)={entry['p_B_not_better']:.4f}")
                print(f"  {name}: " + ", ".join(parts))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
