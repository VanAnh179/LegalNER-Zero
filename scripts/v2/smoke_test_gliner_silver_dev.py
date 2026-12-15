"""5-minute zero-shot smoke benchmark comparing GLiNER backbones strictly on silver_dev.jsonl."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

from legalner_zero.score import score as exact_score


ZERO_SHOT_DESCRIPTIONS = {
    "government agency or official organization": "CO_QUAN",
    "Vietnamese legal document citation or treaty name": "VAN_BAN",
}

FORBIDDEN_EVAL_PATH_MARKERS = ("dev40", "dev_sample_40", "test120", "test_sample_120")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_not_human_eval_split(path: Path, rows: list[dict], dev40_path: Path | None = None) -> None:
    """Enforce N_val_human = 0: never touch dev40 or test120 during M1 backbone selection."""
    lowered = path.as_posix().lower()
    for marker in FORBIDDEN_EVAL_PATH_MARKERS:
        if marker in lowered:
            raise ValueError(f"Zero-shot purity violation: refusing human eval split path {path}")
    if dev40_path is not None and dev40_path.is_file():
        dev40_ids = {r.get("sample_id") for r in _read_jsonl(dev40_path) if r.get("sample_id")}
        silver_ids = {r.get("sample_id") for r in rows if r.get("sample_id")}
        overlap = sorted(dev40_ids & silver_ids)
        if overlap:
            raise ValueError(f"Zero-shot purity violation: silver_dev overlaps dev40 sample_ids: {overlap[:5]}")


def normalize_gliner2_entities(text: str, raw_result: dict) -> set[tuple[int, int, str]]:
    """Convert GLiNER2 extract_entities(..., include_spans=True) output to exact (start, end, label) tuples."""
    entities_block = raw_result.get("entities", raw_result) if isinstance(raw_result, dict) else {}
    if not isinstance(entities_block, dict):
        return set()

    spans: set[tuple[int, int, str]] = set()
    for raw_label, items in entities_block.items():
        mapped_label = ZERO_SHOT_DESCRIPTIONS.get(raw_label)
        if mapped_label is None or not isinstance(items, list):
            continue
        cursor = 0
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("start"), int) and isinstance(item.get("end"), int):
                start, end = item["start"], item["end"]
                if 0 <= start < end <= len(text):
                    spans.add((start, end, mapped_label))
                    cursor = max(cursor, end)
                    continue
            span_text = item.get("text") if isinstance(item, dict) else item
            if not isinstance(span_text, str) or not span_text.strip():
                continue
            needle = span_text.strip()
            idx = text.find(needle, cursor)
            if idx < 0:
                idx = text.find(needle)
            if idx >= 0:
                end = idx + len(needle)
                spans.add((idx, end, mapped_label))
                cursor = max(cursor, end)
    return spans


def _compute_micro_scores(scores_by_label: dict[str, dict]) -> dict:
    tp = sum(int(m["tp"]) for m in scores_by_label.values())
    fp = sum(int(m["fp"]) for m in scores_by_label.values())
    fn = sum(int(m["fn"]) for m in scores_by_label.values())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _select_recommendation(model_reports: list[dict]) -> dict:
    valid = [r for r in model_reports if "error" not in r and "micro" in r]
    if not valid:
        return {
            "selected_model": None,
            "reason": "No candidate backbone completed without error.",
        }
    ranked = sorted(
        valid,
        key=lambda r: (
            r["micro"]["f1"],
            r["scores"].get("CO_QUAN", {}).get("f1", 0.0),
            -r["infer_seconds"],
        ),
        reverse=True,
    )
    best = ranked[0]
    if len(ranked) == 1:
        reason = (
            f"Only {best['model_id']} completed successfully "
            f"(micro F1={best['micro']['f1']:.4f}, infer={best['infer_seconds']:.2f}s)."
        )
    else:
        runner_up = ranked[1]
        delta_f1 = best["micro"]["f1"] - runner_up["micro"]["f1"]
        reason = (
            f"{best['model_id']} achieves higher micro F1 on silver_dev "
            f"({best['micro']['f1']:.4f} vs {runner_up['micro']['f1']:.4f}, delta={delta_f1:+.4f}; "
            f"CO_QUAN F1={best['scores']['CO_QUAN']['f1']:.4f}, VAN_BAN F1={best['scores']['VAN_BAN']['f1']:.4f}; "
            f"infer={best['infer_seconds']:.2f}s vs {runner_up['infer_seconds']:.2f}s)."
        )
    return {
        "selected_model": best["model_id"],
        "micro_f1": best["micro"]["f1"],
        "reason": reason,
    }


def _is_gliner2_model(model_id: str) -> bool:
    return "gliner2" in model_id.lower()


def _try_move_to_device(model, device: str):
    if hasattr(model, "to"):
        try:
            moved = model.to(device)
            return moved if moved is not None else model
        except Exception:
            return model
    return model


def benchmark_gliner_backbone(
    model_id: str,
    silver_dev: list[dict],
    *,
    threshold: float = 0.5,
) -> dict:
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None
        device = "cpu"

    labels = list(ZERO_SHOT_DESCRIPTIONS)
    backend = "gliner2" if _is_gliner2_model(model_id) else "gliner"

    t0 = perf_counter()
    if backend == "gliner2":
        from gliner2 import GLiNER2

        model = GLiNER2.from_pretrained(model_id)
        model = _try_move_to_device(model, device)
    else:
        from gliner import GLiNER

        model = GLiNER.from_pretrained(model_id)
        model = _try_move_to_device(model, device)
    load_sec = perf_counter() - t0

    gold_map = {
        row["segment_id"]: {(e["start"], e["end"], e["label"]) for e in row.get("entities", [])}
        for row in silver_dev
    }
    pred_map: dict[str, set[tuple[int, int, str]]] = {}

    t1 = perf_counter()
    for row in silver_dev:
        text = row["text"]
        if backend == "gliner2":
            raw = model.extract_entities(text, labels, threshold=threshold, include_spans=True)
            pred_map[row["segment_id"]] = normalize_gliner2_entities(text, raw)
        else:
            preds = model.predict_entities(text, labels, threshold=threshold)
            pred_map[row["segment_id"]] = {
                (p["start"], p["end"], ZERO_SHOT_DESCRIPTIONS[p["label"]])
                for p in preds
                if p.get("label") in ZERO_SHOT_DESCRIPTIONS
            }
    infer_sec = perf_counter() - t1

    peak_vram_mb = None
    if torch is not None and device == "cuda":
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    results = exact_score(gold_map, pred_map)
    micro = _compute_micro_scores(results)
    pred_counts = Counter(lab for spans in pred_map.values() for _, _, lab in spans)
    gold_counts = Counter(lab for spans in gold_map.values() for _, _, lab in spans)

    return {
        "model_id": model_id,
        "backend": backend,
        "device": device,
        "segments": len(silver_dev),
        "threshold": threshold,
        "load_seconds": round(load_sec, 3),
        "infer_seconds": round(infer_sec, 3),
        "ms_per_segment": round((infer_sec * 1000.0) / max(len(silver_dev), 1), 2),
        "peak_vram_mb": peak_vram_mb,
        "gold_counts": {"CO_QUAN": gold_counts["CO_QUAN"], "VAN_BAN": gold_counts["VAN_BAN"], "total": sum(gold_counts.values())},
        "pred_counts": {"CO_QUAN": pred_counts["CO_QUAN"], "VAN_BAN": pred_counts["VAN_BAN"], "total": sum(pred_counts.values())},
        "scores": results,
        "micro": micro,
        # Popped by main() and written to --predictions-out, so scores can be re-checked independently.
        "_predictions": {seg: sorted(spans) for seg, spans in pred_map.items()},
    }


def build_smoke_report(
    silver_dev_path: Path,
    silver_dev_rows: list[dict],
    threshold: float,
    model_reports: list[dict],
) -> dict:
    return {
        "silver_dev_file": silver_dev_path.name,
        "silver_dev_sha256": _sha256_file(silver_dev_path),
        "silver_dev_segments": len(silver_dev_rows),
        "threshold": threshold,
        "zero_shot_guard": "verified_not_dev40",
        "label_descriptions": ZERO_SHOT_DESCRIPTIONS,
        "models": model_reports,
        "recommendation": _select_recommendation(model_reports),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-dev", required=True, type=Path, help="silver_dev.jsonl (never dev40!)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["urchade/gliner_multi-v2.1", "fastino/gliner2-base-v1"],
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--merge-inputs", nargs="+", type=Path, help="Merge partial per-model JSON reports")
    parser.add_argument("--out", type=Path, default=Path("outputs/v2/smoke_gliner_silver_dev.json"))
    parser.add_argument(
        "--predictions-out",
        type=Path,
        help="Optional JSONL with every model's predicted spans per segment",
    )
    args = parser.parse_args(argv)

    silver_dev = _read_jsonl(args.silver_dev)
    verify_not_human_eval_split(args.silver_dev, silver_dev, Path("data/annotations/dev_sample_40.jsonl"))

    if args.merge_inputs:
        merged_models: list[dict] = []
        for partial_path in args.merge_inputs:
            payload = json.loads(partial_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "models" in payload:
                merged_models.extend(payload["models"])
            elif isinstance(payload, list):
                merged_models.extend(payload)
            else:
                merged_models.append(payload)
        report = build_smoke_report(args.silver_dev, silver_dev, args.threshold, merged_models)
    else:
        reports = []
        for model_id in args.models:
            try:
                reports.append(benchmark_gliner_backbone(model_id, silver_dev, threshold=args.threshold))
            except Exception as exc:
                reports.append({"model_id": model_id, "error": repr(exc)})
        report = build_smoke_report(args.silver_dev, silver_dev, args.threshold, reports)

    prediction_rows = []
    for model_report in report["models"]:
        predictions = model_report.pop("_predictions", None) if isinstance(model_report, dict) else None
        if predictions is None:
            continue
        text_by_id = {row["segment_id"]: row["text"] for row in silver_dev}
        for segment_id, spans in predictions.items():
            prediction_rows.append(
                {
                    "model_id": model_report["model_id"],
                    "segment_id": segment_id,
                    "entities": [
                        {"start": s, "end": e, "label": lab, "text": text_by_id[segment_id][s:e]} for s, e, lab in spans
                    ],
                }
            )
    if args.predictions_out and prediction_rows:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", encoding="utf-8") as handle:
            for row in prediction_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
