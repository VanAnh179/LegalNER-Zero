"""Gate 2 locked inference for the GLiNER family (B1, M1-mono, M1-biling, M1-full, M1-full context ablation).

Reads configs/v2/locked_eval_g2.json, checks every eval input and checkpoint against its locked SHA-256, and runs each
(system, input, context mode) once. Writes one predictions JSONL per run, slices the PAP_NER subsets from the full
run, logs inference time per run, and finishes with SHA256SUMS.txt. It refuses a non-empty output directory, so a
second run cannot overwrite the first.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from legalner_zero.v2.gliner_training import get_label_maps  # noqa: E402
from legalner_zero.v2.locked_eval import (  # noqa: E402
    gliner_run_plan,
    load_locked_config,
    sha256_file,
    slice_predictions,
    subset_runs,
    verify_inputs,
    write_jsonl,
    write_sha256sums,
)
from train_gliner_v2 import _predict_row_with_context  # noqa: E402

# Candidate floor of the T48 sweep. Any floor at or below the lowest threshold gives the same kept spans: GLiNER's
# greedy flat decoding lets a low-scoring span block only lower-scoring spans, which the thresholds drop anyway.
SCORE_FLOOR = 0.25


def predict_locked(model, rows: list[dict], *, label_style: str, context_mode: str,
                   thresholds: dict[str, float]) -> list[dict]:
    label_to_text, text_to_label = get_label_maps(label_style)
    labels = list(label_to_text.values())
    floor = min(SCORE_FLOOR, *thresholds.values())
    out = []
    for row in rows:
        scored = _predict_row_with_context(
            model, row, labels, text_to_label, context_mode=context_mode, min_threshold=floor
        )
        kept = sorted(
            (p for p in scored if p["score"] >= thresholds[p["label"]]),
            key=lambda p: (p["start"], p["end"], p["label"]),
        )
        out.append({"segment_id": row["segment_id"], "text": row["text"], "entities": kept})
    return out


def check_offsets(preds: list[dict]) -> int:
    bad = 0
    for row in preds:
        for ent in row["entities"]:
            if row["text"][ent["start"]:ent["end"]] != ent["text"]:
                bad += 1
    return bad


def load_system(system: dict, model_dirs: dict[str, Path], name: str, device):
    from gliner import GLiNER

    if "checkpoint" in system:
        model_dir = model_dirs.get(name)
        if model_dir is None:
            raise ValueError(f"{name}: pass --model-dir {name}=<best_model dir>")
        digest = sha256_file(model_dir / "pytorch_model.bin")
        if digest != system["checkpoint"]["pytorch_model_sha256"]:
            raise ValueError(f"{name}: pytorch_model.bin SHA-256 {digest} != locked checkpoint")
        model = GLiNER.from_pretrained(str(model_dir))
        source = {"model_dir": str(model_dir), "pytorch_model_sha256": digest}
    else:
        spec = system["model"]
        model = GLiNER.from_pretrained(spec["hf_repo"], revision=spec["revision"])
        source = dict(spec)
    model.to(device)
    model.eval()
    return model, source


def environment(device) -> dict:
    import gliner
    import torch
    import transformers

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gliner": gliner.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        env["gpu_name"] = torch.cuda.get_device_name(device)
    return env


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--inputs-dir", required=True, type=Path)
    parser.add_argument("--model-dir", action="append", default=[], metavar="SYSTEM=DIR",
                        help="best_model directory of a trained system, e.g. M1-full=/tmp/m1_full/best_model")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--code-ref", default=os.environ.get("LEGALNER_CODE_REF", "unknown"),
                        help="git commit the run was made from")
    parser.add_argument("--systems", nargs="+", help="Restrict to these systems (default: the locked plan)")
    args = parser.parse_args(argv)

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty: the locked run has already been made")
    config = load_locked_config(args.lock)
    rows_by_input = verify_inputs(config, args.inputs_dir)
    model_dirs = {}
    for item in args.model_dir:
        name, _, path = item.partition("=")
        model_dirs[name] = Path(path)

    runs = gliner_run_plan(config)
    if args.systems:
        runs = [run for run in runs if run["system"] in args.systems]

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out_dir / "predictions"
    manifest = {
        "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "code_ref": args.code_ref,
        "lock_sha256": sha256_file(args.lock),
        "lock_version": config["version"],
        "zero_shot_purity": config["zero_shot_purity"],
        "environment": environment(device),
        "systems": {},
        "runs": [],
        "subsets": [],
    }
    timing_path = args.out_dir / "inference_timing.jsonl"
    t_total = perf_counter()
    full_preds: dict[tuple[str, str], list[dict]] = {}

    for system_name in dict.fromkeys(run["system"] for run in runs):
        system = config["systems"][system_name]
        t_load = perf_counter()
        model, source = load_system(system, model_dirs, system_name, device)
        load_seconds = round(perf_counter() - t_load, 3)
        max_len = getattr(model.config, "max_len", None)
        manifest["systems"][system_name] = {"source": source, "load_seconds": load_seconds, "max_len": max_len}
        print(f"[load] {system_name} in {load_seconds}s ({source})", flush=True)
        for run in (r for r in runs if r["system"] == system_name):
            rows = rows_by_input[run["input"]]
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = perf_counter()
            with torch.no_grad():
                preds = predict_locked(model, rows, label_style=run["label_style"],
                                       context_mode=run["context_mode"], thresholds=run["thresholds"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = perf_counter() - t0
            bad = check_offsets(preds)
            if bad:
                raise RuntimeError(f"{run['run_id']}: {bad} predicted spans do not match their text")
            path = pred_dir / run["tier"] / run["input"] / f"{system_name}__{run['context_mode']}.jsonl"
            write_jsonl(path, preds)
            full_preds[(run["input"], f"{system_name}__{run['context_mode']}")] = preds
            record = {
                **run,
                "predictions": path.relative_to(args.out_dir).as_posix(),
                "rows": len(rows),
                "entities": sum(len(p["entities"]) for p in preds),
                "seconds": round(seconds, 3),
                "rows_per_second": round(len(rows) / seconds, 2) if seconds else None,
                "ms_per_row": round(1000 * seconds / len(rows), 2),
                "rows_over_max_len_words": sum(len(r["text"].split()) > max_len for r in rows) if max_len else None,
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                if device.type == "cuda" else None,
            }
            manifest["runs"].append(record)
            with timing_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[run] {run['run_id']}: {record['rows']} rows, {record['entities']} entities, "
                  f"{record['seconds']}s ({record['ms_per_row']} ms/row)", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tiers = sorted({run["tier"] for run in runs})
    for sub in subset_runs(config, tiers):
        for (input_name, key), preds in full_preds.items():
            if input_name != sub["subset_of"]:
                continue
            path = pred_dir / sub["tier"] / sub["input"] / f"{key}.jsonl"
            sliced = slice_predictions(preds, rows_by_input[sub["input"]])
            write_jsonl(path, sliced)
            manifest["subsets"].append({**sub, "predictions": path.relative_to(args.out_dir).as_posix(),
                                        "sliced_from": key, "rows": len(sliced)})

    manifest["total_seconds"] = round(perf_counter() - t_total, 3)
    manifest["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    write_sha256sums(args.out_dir)
    print(f"[done] {len(manifest['runs'])} runs, {len(manifest['subsets'])} subset files, "
          f"{manifest['total_seconds']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
