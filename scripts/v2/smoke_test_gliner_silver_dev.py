"""5-minute zero-shot smoke benchmark comparing GLiNER backbones strictly on silver_dev.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from legalner_zero.score import score as exact_score


ZERO_SHOT_DESCRIPTIONS = {
    "government agency or official organization": "CO_QUAN",
    "Vietnamese legal document citation or treaty name": "VAN_BAN",
}


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def benchmark_gliner_backbone(
    model_id: str,
    silver_dev: list[dict],
    *,
    threshold: float = 0.5,
) -> dict:
    from gliner import GLiNER  # Lazy import so module tests stay dependency-free.

    t0 = perf_counter()
    model = GLiNER.from_pretrained(model_id)
    load_sec = perf_counter() - t0

    gold_map = {
        row["segment_id"]: {(e["start"], e["end"], e["label"]) for e in row.get("entities", [])}
        for row in silver_dev
    }
    pred_map: dict[str, set[tuple[int, int, str]]] = {}

    t1 = perf_counter()
    labels = list(ZERO_SHOT_DESCRIPTIONS)
    for row in silver_dev:
        preds = model.predict_entities(row["text"], labels, threshold=threshold)
        pred_map[row["segment_id"]] = {
            (p["start"], p["end"], ZERO_SHOT_DESCRIPTIONS[p["label"]])
            for p in preds
            if p.get("label") in ZERO_SHOT_DESCRIPTIONS
        }
    infer_sec = perf_counter() - t1

    results = exact_score(gold_map, pred_map)
    return {
        "model_id": model_id,
        "segments": len(silver_dev),
        "threshold": threshold,
        "load_seconds": round(load_sec, 3),
        "infer_seconds": round(infer_sec, 3),
        "scores": results,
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
    parser.add_argument("--out", type=Path, default=Path("outputs/v2/smoke_gliner_silver_dev.json"))
    args = parser.parse_args(argv)

    silver_dev = _read_jsonl(args.silver_dev)
    reports = []
    for model_id in args.models:
        try:
            reports.append(benchmark_gliner_backbone(model_id, silver_dev, threshold=args.threshold))
        except Exception as exc:
            reports.append({"model_id": model_id, "error": str(exc)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
