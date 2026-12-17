"""Summarize T48 (M1-mono / M1-biling / M1-full) silver_dev results and propose locked thresholds.

Inputs per model: the unzipped Kaggle bundle (train_gliner_summary.json, context_ablation/). Everything is scored on
silver_dev only. Besides the in-sample tuned scores of the ablation, it estimates out-of-sample F1 with
leave-one-document-out cross-validation (11 source documents): thresholds are chosen on 10 documents and applied to the
held-out one, for two selection rules: raw argmax of per-label F1 and argmax of the 3-point smoothed F1 curve
(prefers the middle of a flat plateau over its edge). Ties go to the threshold closest to 0.5.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from legalner_zero.score import LABELS
from legalner_zero.v2.gliner_training import sha256_file
from legalner_zero.v2.score_extended import paired_bootstrap

MODELS = ("mono", "biling", "full")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def label_counts(gold: dict, scored: dict, label: str, tau: float, sids) -> Counter:
    c = Counter()
    for sid in sids:
        g = {s for s in gold[sid] if s[2] == label}
        p = {(e["start"], e["end"], e["label"]) for e in scored.get(sid, []) if e["label"] == label and e["score"] >= tau}
        c["tp"] += len(g & p)
        c["fp"] += len(p - g)
        c["fn"] += len(g - p)
    return c


def f1(c: Counter) -> float:
    den = 2 * c["tp"] + c["fp"] + c["fn"]
    return 2 * c["tp"] / den if den else 0.0


def choose_tau(gold, scored, label, sids, grid, *, smooth: bool) -> float:
    curve = [f1(label_counts(gold, scored, label, tau, sids)) for tau in grid]
    if smooth:
        curve = [sum(curve[max(0, i - 1): i + 2]) / len(curve[max(0, i - 1): i + 2]) for i in range(len(curve))]
    best = max(curve)
    candidates = [tau for tau, value in zip(grid, curve) if abs(value - best) < 1e-12]
    return min(candidates, key=lambda tau: (abs(tau - 0.5), tau))


def micro(gold, scored, taus, sids) -> dict:
    total = Counter()
    per = {}
    for label in LABELS:
        c = label_counts(gold, scored, label, taus[label], sids)
        per[label] = round(f1(c), 4)
        total.update(c)
    p = total["tp"] / (total["tp"] + total["fp"]) if total["tp"] + total["fp"] else 0.0
    r = total["tp"] / (total["tp"] + total["fn"]) if total["tp"] + total["fn"] else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1(total), 4), **{f"f1_{k}": v for k, v in per.items()},
            "tp": total["tp"], "fp": total["fp"], "fn": total["fn"]}


def lodo_cv(gold, scored, docs: dict[str, list[str]], grid, *, smooth: bool) -> dict:
    pooled = {label: Counter() for label in LABELS}
    chosen = []
    for doc, held in docs.items():
        train_sids = [sid for d, sids in docs.items() if d != doc for sid in sids]
        taus = {label: choose_tau(gold, scored, label, train_sids, grid, smooth=smooth) for label in LABELS}
        chosen.append(taus)
        for label in LABELS:
            pooled[label].update(label_counts(gold, scored, label, taus[label], held))
    total = Counter()
    for label in LABELS:
        total.update(pooled[label])
    return {
        "f1": round(f1(total), 4),
        **{f"f1_{label}": round(f1(pooled[label]), 4) for label in LABELS},
        "tau_range": {label: [min(t[label] for t in chosen), max(t[label] for t in chosen)] for label in LABELS},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/v2/t48_m1"), help="Holds <model>/unz/ bundles")
    parser.add_argument("--silver-dev", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    dev = _read_jsonl(args.silver_dev)
    gold = {r["segment_id"]: {(e["start"], e["end"], e["label"]) for e in r["entities"]} for r in dev}
    docs: dict[str, list[str]] = {}
    for r in dev:
        docs.setdefault(r["sample_id"], []).append(r["segment_id"])
    all_sids = list(gold)

    out = {"silver_dev_sha256": sha256_file(args.silver_dev), "segments": len(dev), "documents": len(docs), "models": {}}
    for model in MODELS:
        root = args.runs_dir / model / "unz"
        if not (root / "train_gliner_summary.json").is_file():
            continue
        summary = json.loads((root / "train_gliner_summary.json").read_text(encoding="utf-8"))
        ablation = json.loads((root / "context_ablation" / "context_ablation.json").read_text(encoding="utf-8"))
        grid = tuple(ablation["threshold_grid"])
        entry = {
            "best_epoch": summary["best_epoch"],
            "train_wall_seconds": summary["wall_seconds"],
            "epochs": [{k: e[k] for k in ("epoch", "train_loss", "hard_neg_loss", "silver_dev_exact_f1",
                                          "silver_dev_co_quan_f1", "silver_dev_van_ban_f1", "tuned_thresholds")}
                       for e in summary["epochs"]],
            "data_stats": summary["data_stats"],
            "modes": {},
        }
        fixed = {"CO_QUAN": 0.5, "VAN_BAN": 0.5}

        def at_fixed(scored):
            return {sid: {(e["start"], e["end"], e["label"]) for e in scored.get(sid, []) if e["score"] >= 0.5} for sid in gold}

        base_scored = {row["segment_id"]: row["entities"] for row in _read_jsonl(root / "context_ablation" / "scored_no_context.jsonl")}
        for mode, res in ablation["modes"].items():
            scored = {row["segment_id"]: row["entities"] for row in _read_jsonl(root / "context_ablation" / f"scored_{mode}.jsonl")}
            boot = paired_bootstrap(gold, at_fixed(base_scored), at_fixed(scored), n_resamples=1000)["metrics"]["exact_micro_f1"]
            smooth_taus = {label: choose_tau(gold, scored, label, all_sids, grid, smooth=True) for label in LABELS}
            ci = res.get("vs_no_context", {}).get("metrics", {}).get("exact_micro_f1", {}).get("B_minus_A")
            entry["modes"][mode] = {
                "tuned_taus": res["tuned_thresholds"],
                "tuned": micro(gold, scored, res["tuned_thresholds"], all_sids),
                "fixed_0_5": micro(gold, scored, fixed, all_sids),
                "fixed_0_5_vs_no_context": {"ci95_B_minus_A": boot.get("B_minus_A"), "p_not_better": boot.get("p_B_not_better")},
                "smoothed_taus": smooth_taus,
                "smoothed": micro(gold, scored, smooth_taus, all_sids),
                "iou_f1_tuned": res["tuned"]["micro"]["iou"]["f1"],
                "delta_vs_no_context_ci95": ci,
                "cv_raw": lodo_cv(gold, scored, docs, grid, smooth=False),
                "cv_smoothed": lodo_cv(gold, scored, docs, grid, smooth=True),
            }
        out["models"][model] = entry
    # Model-vs-model at the untuned threshold 0.5 (no selection bias), per context mode.
    comparisons = {}
    for mode in ("no_context", "heading_only"):
        preds = {}
        for model in out["models"]:
            path = args.runs_dir / model / "unz" / "context_ablation" / f"scored_{mode}.jsonl"
            preds[model] = {
                row["segment_id"]: {(e["start"], e["end"], e["label"]) for e in row["entities"] if e["score"] >= 0.5}
                for row in _read_jsonl(path)
            }
        for a, b in (("mono", "biling"), ("mono", "full"), ("biling", "full")):
            if a in preds and b in preds:
                boot = paired_bootstrap(gold, preds[a], preds[b], n_resamples=1000)["metrics"]["exact_micro_f1"]
                comparisons[f"{mode}:{b}_minus_{a}"] = {"ci95": boot.get("B_minus_A"), "p_not_better": boot.get("p_B_not_better")}
    out["model_comparisons_tau_0_5"] = comparisons

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for model, entry in out["models"].items():
        print(f"## M1-{model} (best epoch {entry['best_epoch']})")
        print("| mode | tuned τ CQ/VB | F1 tuned | F1 τ=0.5 | smoothed τ CQ/VB | F1 smoothed | CV F1 raw | CV F1 smoothed |")
        for mode, m in entry["modes"].items():
            print(f"| {mode} | {m['tuned_taus']['CO_QUAN']:.2f}/{m['tuned_taus']['VAN_BAN']:.2f} | {m['tuned']['f1']:.4f} | "
                  f"{m['fixed_0_5']['f1']:.4f} | {m['smoothed_taus']['CO_QUAN']:.2f}/{m['smoothed_taus']['VAN_BAN']:.2f} | "
                  f"{m['smoothed']['f1']:.4f} | {m['cv_raw']['f1']:.4f} | {m['cv_smoothed']['f1']:.4f} |")


if __name__ == "__main__":
    main()
