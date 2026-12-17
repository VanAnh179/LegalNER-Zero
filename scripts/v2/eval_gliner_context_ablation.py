"""Context ablation and independent per-label threshold sweep for a trained LegalGLiNER-Zero checkpoint.

Runs the 5 context modes on silver_dev only. For each mode it scores every candidate span once (low floor
threshold), then sweeps tau_CO_QUAN and tau_VAN_BAN independently, and also reports the fixed 0.5 baseline and the
joint 2-D grid optimum of micro F1. Each mode is compared with no_context by paired bootstrap at its own tuned taus.
Thresholds are tuned and scored on the same silver_dev, so the tuned numbers are optimistic selection scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from legalner_zero.score import LABELS  # noqa: E402
from legalner_zero.v2.gliner_training import (  # noqa: E402
    get_label_maps,
    sha256_file,
    tune_per_label_thresholds,
    verify_not_human_eval_split,
)
from legalner_zero.v2.score_extended import paired_bootstrap, score_extended  # noqa: E402
from legalner_zero.v2.selective_context import CONTEXT_MODES  # noqa: E402
from train_gliner_v2 import _predict_row_with_context  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def apply_thresholds(scored: dict[str, list[dict]], taus: dict[str, float]) -> dict[str, set]:
    return {
        sid: {(p["start"], p["end"], p["label"]) for p in preds if p["score"] >= taus[p["label"]]}
        for sid, preds in scored.items()
    }


def sweep_mode(gold: dict, scored: dict[str, list[dict]], grid: tuple[float, ...]) -> dict:
    tuned = tune_per_label_thresholds(gold, scored, threshold_grid=grid)
    taus = tuned["thresholds"]
    curves = {
        label: [
            {"tau": tau, **{k: score_extended(gold, apply_thresholds(scored, {**taus, label: tau}))[label]["exact"][k]
                            for k in ("precision", "recall", "f1")}}
            for tau in grid
        ]
        for label in LABELS
    }
    best_joint = {"f1": -1.0}
    for tau_cq in grid:
        for tau_vb in grid:
            f1 = score_extended(gold, apply_thresholds(scored, {"CO_QUAN": tau_cq, "VAN_BAN": tau_vb}))["micro"]["exact"]["f1"] or 0.0
            if f1 > best_joint["f1"]:
                best_joint = {"CO_QUAN": tau_cq, "VAN_BAN": tau_vb, "f1": f1}
    return {
        "tuned_thresholds": taus,
        "tuned": score_extended(gold, apply_thresholds(scored, taus)),
        "fixed_0_5": score_extended(gold, apply_thresholds(scored, {"CO_QUAN": 0.5, "VAN_BAN": 0.5})),
        "joint_grid_best": best_joint,
        "per_label_curves": curves,
    }


def _f(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def format_table(model_name: str, results: dict) -> str:
    lines = [
        f"### {model_name}",
        "",
        "| Ngữ cảnh | τ CO_QUAN | τ VAN_BAN | P | R | F1 exact | F1 CO_QUAN | F1 VAN_BAN | F1 IoU | F1 τ=0,5 | Δ F1 so no_context [95% CI] |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, res in results["modes"].items():
        t = res["tuned"]
        delta = res.get("vs_no_context")
        if delta:
            ci = delta["metrics"]["exact_micro_f1"]["B_minus_A"]
            d = (t["micro"]["exact"]["f1"] or 0) - (results["modes"]["no_context"]["tuned"]["micro"]["exact"]["f1"] or 0)
            delta_cell = f"{d:+.4f} [{ci['low']:+.4f}; {ci['high']:+.4f}]" if ci else f"{d:+.4f}"
        else:
            delta_cell = "—"
        lines.append(
            f"| {mode} | {res['tuned_thresholds']['CO_QUAN']:.2f} | {res['tuned_thresholds']['VAN_BAN']:.2f} | "
            f"{_f(t['micro']['exact']['precision'])} | {_f(t['micro']['exact']['recall'])} | {_f(t['micro']['exact']['f1'])} | "
            f"{_f(t['CO_QUAN']['exact']['f1'])} | {_f(t['VAN_BAN']['exact']['f1'])} | {_f(t['micro']['iou']['f1'])} | "
            f"{_f(res['fixed_0_5']['micro']['exact']['f1'])} | {delta_cell} |"
        )
    return "\n".join(lines)


def run_ablation(model, dev_rows: list[dict], *, label_style: str, grid: tuple[float, ...],
                 modes: tuple[str, ...], out_dir: Path, n_resamples: int = 1000) -> dict:
    label_to_text, text_to_label = get_label_maps(label_style)
    labels = list(label_to_text.values())
    gold = {r["segment_id"]: {(e["start"], e["end"], e["label"]) for e in r.get("entities", [])} for r in dev_rows}
    floor = min(0.25, min(grid))
    results: dict = {"modes": {}, "threshold_grid": list(grid), "score_floor": floor}
    scored_by_mode: dict[str, dict[str, list[dict]]] = {}
    for mode in modes:
        t0 = perf_counter()
        scored = {
            row["segment_id"]: _predict_row_with_context(
                model, row, labels, text_to_label, context_mode=mode, min_threshold=floor
            )
            for row in dev_rows
        }
        scored_by_mode[mode] = scored
        _write_jsonl(
            out_dir / f"scored_{mode}.jsonl",
            [{"segment_id": sid, "entities": preds} for sid, preds in scored.items()],
        )
        res = sweep_mode(gold, scored, grid)
        res["seconds"] = round(perf_counter() - t0, 2)
        results["modes"][mode] = res
        print(f"[ablation] {mode}: tuned {res['tuned_thresholds']} micro F1 "
              f"{res['tuned']['micro']['exact']['f1']}", flush=True)
    if "no_context" in scored_by_mode:
        base = apply_thresholds(scored_by_mode["no_context"], results["modes"]["no_context"]["tuned_thresholds"])
        for mode in modes:
            if mode == "no_context":
                continue
            other = apply_thresholds(scored_by_mode[mode], results["modes"][mode]["tuned_thresholds"])
            results["modes"][mode]["vs_no_context"] = paired_bootstrap(gold, base, other, n_resamples=n_resamples)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--dev-jsonl", required=True, type=Path, help="silver_dev with heading/before/after (never dev40/test120)")
    parser.add_argument("--config", type=Path, default=Path("configs/v2/train_gliner_v2.json"))
    parser.add_argument("--modes", nargs="+", choices=CONTEXT_MODES, default=list(CONTEXT_MODES))
    parser.add_argument("--name", default=None, help="Model name for the table, e.g. M1-full")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    dev_rows = _read_jsonl(args.dev_jsonl)
    verify_not_human_eval_split(args.dev_jsonl, dev_rows)
    grid = tuple(float(x) for x in config["threshold_grid"])

    import torch
    from gliner import GLiNER

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GLiNER.from_pretrained(str(args.model_dir))
    model.to(device)
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    with torch.no_grad():
        results = run_ablation(model, dev_rows, label_style=config.get("label_style", "en_desc"), grid=grid,
                               modes=tuple(args.modes), out_dir=args.out_dir, n_resamples=args.bootstrap)
    name = args.name or args.model_dir.name
    results.update({
        "model": name,
        "model_dir": str(args.model_dir),
        "device": str(device),
        "dev_jsonl_sha256": sha256_file(args.dev_jsonl),
        "segments": len(dev_rows),
        "zero_shot_purity": config["zero_shot_purity"],
        "wall_seconds": round(perf_counter() - t0, 2),
    })
    (args.out_dir / "context_ablation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    table = format_table(name, results)
    (args.out_dir / "context_ablation.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
