"""Package and submit LegalGoLLIE-Zero (Qwen2.5-3B-Instruct 4-bit QLoRA 0-shot) training to Kaggle GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from legalner_zero.v2.selective_context import CONTEXT_MODES


def build_kaggle_gollie_script(
    sources: dict[str, str],
    trainer_source: str,
    infer_source: str,
    config_json: str,
    *,
    context_mode: str,
    b2_base_model: str = "Qwen/Qwen2.5-14B-Instruct",
    b2_batch_size: int = 4,
) -> str:
    return f'''import datetime
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

WORK = Path("/kaggle/working")
OUT_DIR = WORK / "gollie_qlora"
START = time.monotonic()
B2_BASE_MODEL = {b2_base_model!r}
B2_BATCH_SIZE = {int(b2_batch_size)}
STATUS = {{
    "state": "initializing",
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "context_mode": {context_mode!r},
    "b2_base_model": B2_BASE_MODEL or None,
}}


def log(msg: str) -> None:
    print(f"[{{time.monotonic() - START:.1f}}s] {{msg}}", flush=True)


def save_status() -> None:
    path = WORK / "kaggle_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def find_input_file(filename: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{{filename}}", recursive=True))
    assert hits, f"Could not locate {{filename}} under /kaggle/input"
    return Path(hits[0])


def main() -> None:
    save_status()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    log("Installing transformers, accelerate, bitsandbytes, peft (preserving Kaggle CUDA torch)")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--upgrade",
            "transformers>=4.46.0,<5",
            "accelerate>=0.34.0",
            "bitsandbytes>=0.45.0",
            "peft>=0.13.0",
        ],
        check=True,
        timeout=600,
    )

    import bitsandbytes as bnb
    import peft
    import torch
    import transformers

    assert torch.cuda.is_available(), "CUDA GPU required for 4-bit QLoRA training"
    STATUS["environment"] = {{
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "transformers": transformers.__version__,
        "bitsandbytes": getattr(bnb, "__version__", "unknown"),
        "peft": peft.__version__,
    }}
    STATUS["state"] = "training"
    save_status()
    log("Runtime ready: " + json.dumps(STATUS["environment"]))

    train_path = find_input_file("silver_train.jsonl")
    dev_path = find_input_file("silver_dev.jsonl")
    log(f"Inputs: train={{train_path}} dev={{dev_path}}")

    with TemporaryDirectory(prefix="legalner-v2-gollie-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        pkg_v2 = pkg_root / "v2"
        pkg_v2.mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")

        cfg_path = root / "train_gollie_qlora.json"
        cfg_path.write_text({config_json!r}, encoding="utf-8")
        trainer_path = root / "train_gollie_qlora.py"
        trainer_path.write_text({trainer_source!r}, encoding="utf-8")
        infer_path = root / "infer_gollie_v2.py"
        infer_path.write_text({infer_source!r}, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        subprocess.run(
            [
                sys.executable,
                str(trainer_path),
                "--train-jsonl", str(train_path),
                "--dev-jsonl", str(dev_path),
                "--config", str(cfg_path),
                "--context-mode", {context_mode!r},
                "--out-dir", str(OUT_DIR),
            ],
            check=True,
            env=env,
        )

        # Save M2 artifacts immediately before starting B2 so M2 is safe even if B2 hits any runtime issue.
        zip_path = WORK / "gollie_qlora_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in sorted(OUT_DIR.rglob("*")):
                if fp.is_file():
                    zf.write(fp, arcname=fp.relative_to(OUT_DIR).as_posix())
        STATUS["m2_summary"] = json.loads((OUT_DIR / "train_gollie_summary.json").read_text(encoding="utf-8"))
        STATUS["m2_wall_seconds"] = round(time.monotonic() - START, 3)

        if B2_BASE_MODEL:
            STATUS["state"] = "evaluating_b2"
            save_status()
            log(f"M2 completed in {{STATUS['m2_wall_seconds']}}s; running B2 0-shot ceiling ({{B2_BASE_MODEL}}) on silver_dev")
            b2_preds_path = OUT_DIR / "b2_silver_dev_predictions.jsonl"
            b2_summary_path = OUT_DIR / "b2_silver_dev_summary.json"
            subprocess.run(
                [
                    sys.executable,
                    str(infer_path),
                    "--input", str(dev_path),
                    "--out", str(b2_preds_path),
                    "--summary-out", str(b2_summary_path),
                    "--base-model", B2_BASE_MODEL,
                    "--context-mode", {context_mode!r},
                    "--batch-size", str(B2_BATCH_SIZE),
                ],
                check=True,
                env=env,
            )

            # Score M2 vs B2 (raw & +View3) with Paired Bootstrap 95% CI on silver_dev.
            sys.path.insert(0, directory)
            from legalner_zero.v2.gollie_training import decode_and_project_gollie_output
            from legalner_zero.v2.score_extended import paired_bootstrap, score_extended

            dev_rows = [json.loads(line) for line in dev_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            gold_map = {{
                r["segment_id"]: {{(e["start"], e["end"], e["label"]) for e in r.get("entities", [])}}
                for r in dev_rows
            }}
            dev_by_id = {{r["segment_id"]: r for r in dev_rows}}

            def _load_pred_maps(pred_file: Path):
                raw_map, v3_map = {{}}, {{}}
                rows_p = [json.loads(line) for line in pred_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                for p in rows_p:
                    sid = p["segment_id"]
                    raw_map[sid] = {{(e["start"], e["end"], e["label"]) for e in p.get("entities", [])}}
                    if "entities_view3" in p:
                        v3_ents = p["entities_view3"]
                    else:
                        src = dev_by_id[sid]
                        v3_ents = decode_and_project_gollie_output(
                            p.get("raw_output", ""),
                            src["text"],
                            apply_view3=True,
                            is_document_header=str(src.get("section_id", "")).endswith(":preamble"),
                        )
                    v3_map[sid] = {{(e["start"], e["end"], e["label"]) for e in v3_ents}}
                return raw_map, v3_map

            m2_raw, m2_v3 = _load_pred_maps(OUT_DIR / "silver_dev_predictions.jsonl")
            b2_raw, b2_v3 = _load_pred_maps(b2_preds_path)

            comparison = {{
                "eval_split": "silver_dev.jsonl",
                "segments": len(dev_rows),
                "context_mode": {context_mode!r},
                "m2_base_model": STATUS["m2_summary"]["base_model"],
                "m2_best_epoch": STATUS["m2_summary"]["best_epoch"],
                "b2_base_model": B2_BASE_MODEL,
                "b2_infer_summary": json.loads(b2_summary_path.read_text(encoding="utf-8")),
                "m2_raw": score_extended(gold_map, m2_raw, threshold=0.5),
                "m2_view3": score_extended(gold_map, m2_v3, threshold=0.5),
                "b2_raw": score_extended(gold_map, b2_raw, threshold=0.5),
                "b2_view3": score_extended(gold_map, b2_v3, threshold=0.5),
                "paired_bootstrap_raw_m2_vs_b2": paired_bootstrap(
                    gold_map, m2_raw, b2_raw, threshold=0.5, n_resamples=2000, seed=20261215
                ),
                "paired_bootstrap_view3_m2_vs_b2": paired_bootstrap(
                    gold_map, m2_v3, b2_v3, threshold=0.5, n_resamples=2000, seed=20261215
                ),
            }}
            (OUT_DIR / "m2_vs_b2_silver_dev_comparison.json").write_text(
                json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            STATUS["b2_summary"] = comparison["b2_infer_summary"]
            STATUS["m2_vs_b2_headline"] = {{
                "m2_raw_exact_f1": comparison["m2_raw"]["micro"]["exact"]["f1"],
                "m2_view3_exact_f1": comparison["m2_view3"]["micro"]["exact"]["f1"],
                "b2_raw_exact_f1": comparison["b2_raw"]["micro"]["exact"]["f1"],
                "b2_view3_exact_f1": comparison["b2_view3"]["micro"]["exact"]["f1"],
            }}
            log("M2 vs B2 headline: " + json.dumps(STATUS["m2_vs_b2_headline"]))

    zip_path = WORK / "gollie_qlora_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(OUT_DIR).as_posix())

    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["summary"] = json.loads((OUT_DIR / "train_gollie_summary.json").read_text(encoding="utf-8"))
    save_status()
    log(f"Completed in {{STATUS['total_wall_seconds']}}s -> {{zip_path}}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        STATUS["state"] = "failed"
        STATUS["error"] = repr(exc)
        STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
        save_status()
        raise
'''


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, help="Kaggle username/kernel-slug")
    parser.add_argument("--silver-dataset", help="Kaggle dataset containing silver_train.jsonl & silver_dev.jsonl")
    parser.add_argument("--distill-kernel", help="Optional Kaggle kernel slug providing silver outputs")
    parser.add_argument("--context-mode", default="heading_only", choices=CONTEXT_MODES)
    parser.add_argument("--config", type=Path, default=Path("configs/v2/train_gollie_qlora.json"))
    parser.add_argument("--b2-base-model", default="Qwen/Qwen2.5-14B-Instruct", help="Optional 0-shot B2 ceiling model on silver_dev (pass '' to skip)")
    parser.add_argument("--b2-batch-size", type=int, default=4)
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100"))
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--dry-run", action="store_true", help="Build kernel bundle locally without pushing")
    args = parser.parse_args(argv)

    if not args.silver_dataset and not args.distill_kernel:
        parser.error("Specify either --silver-dataset or --distill-kernel")
    for arg_name, val in (
        ("--kernel", args.kernel),
        ("--silver-dataset", args.silver_dataset),
        ("--distill-kernel", args.distill_kernel),
    ):
        if val and not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", val):
            parser.error(f"{arg_name} must be username/slug")

    root = Path(__file__).resolve().parents[2]
    rel_files = (
        "score.py",
        "structure.py",
        "v2/__init__.py",
        "v2/structure_v2.py",
        "v2/selective_context.py",
        "v2/guideline_schema.py",
        "v2/guideline_verifier.py",
        "v2/data_prep.py",
        "v2/score_extended.py",
        "v2/gliner_training.py",
        "v2/gollie_training.py",
    )
    sources = {rel: (root / "src/legalner_zero" / rel).read_text(encoding="utf-8") for rel in rel_files}
    trainer_source = (root / "scripts/v2/train_gollie_qlora.py").read_text(encoding="utf-8")
    infer_source = (root / "scripts/v2/infer_gollie_v2.py").read_text(encoding="utf-8")
    config_json = args.config.read_text(encoding="utf-8")

    code = build_kaggle_gollie_script(
        sources,
        trainer_source,
        infer_source,
        config_json,
        context_mode=args.context_mode,
        b2_base_model=args.b2_base_model,
        b2_batch_size=args.b2_batch_size,
    )

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_v2_train_gollie.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.silver_dataset] if args.silver_dataset else [],
        "kernel_sources": [args.distill_kernel] if args.distill_kernel else [],
        "competition_sources": [],
        "model_sources": [],
    }

    with TemporaryDirectory(prefix="kaggle-v2-gollie-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            print(f"Dry-run OK: packaged {len(code)} chars for kernel {args.kernel}")
            return
        subprocess.run(
            [args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator],
            check=True,
        )


if __name__ == "__main__":
    main()
