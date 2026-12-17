"""Package and submit LegalGLiNER-Zero (M1-mono / M1-biling / full) training to Kaggle GPU with isolated protobuf>=7 venv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from legalner_zero.v2.gliner_training import TRAIN_MODES
from legalner_zero.v2.selective_context import CONTEXT_MODES


def build_kaggle_gliner_script(
    sources: dict[str, str],
    runner_source: str,
    config_json: str,
    *,
    mode: str,
    context_mode: str,
    train_filename: str,
    ablation_source: str | None = None,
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
OUT_DIR = WORK / f"gliner_v2_{mode}"
# Keep the venv out of /kaggle/working so it is not saved as kernel output.
VENV_DIR = Path("/tmp/.venv_gliner_pb7")
START = time.monotonic()
STATUS = {{
    "state": "initializing",
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "mode": {mode!r},
    "context_mode": {context_mode!r},
    "train_filename": {train_filename!r},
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


def bootstrap_isolated_protobuf7_venv() -> Path:
    """Create an isolated venv inheriting Kaggle CUDA torch while upgrading protobuf>=7 for mDeBERTa GLiNER."""
    if not VENV_DIR.exists():
        log(f"Creating isolated venv with --system-site-packages at {{VENV_DIR}}")
        # Kaggle's Debian python has no ensurepip: create the venv without pip and install into it
        # with the system pip (`pip --python`), which resolves against the inherited system packages.
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(VENV_DIR)], check=True
        )
    venv_py = VENV_DIR / "bin" / "python"
    log("Installing isolated protobuf>=7,<8, gliner==0.2.30, sentencepiece inside venv")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--python",
            str(venv_py),
            "install",
            "--quiet",
            "--ignore-installed",
            "protobuf>=7.0,<8",
        ],
        check=True,
        timeout=300,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--python",
            str(venv_py),
            "install",
            "--quiet",
            "gliner==0.2.30",
            "sentencepiece",
            "protobuf>=7.0,<8",
        ],
        check=True,
        timeout=600,
    )
    return venv_py


def main() -> None:
    save_status()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    venv_py = bootstrap_isolated_protobuf7_venv()
    env_probe = subprocess.check_output(
        [
            str(venv_py),
            "-c",
            "import json, google.protobuf, gliner, torch, transformers; "
            "from gliner.data_processing.collator import SpanDataCollator; "
            "print(json.dumps({{'torch': torch.__version__, 'cuda': torch.version.cuda, "
            "'gpu_available': torch.cuda.is_available(), "
            "'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', "
            "'protobuf': google.protobuf.__version__, 'gliner': gliner.__version__, "
            "'collator': SpanDataCollator.__name__, "
            "'transformers': transformers.__version__}}))",
        ],
        text=True,
    ).strip()
    STATUS["environment"] = json.loads(env_probe)
    STATUS["state"] = "training"
    save_status()
    log("Isolated GLiNER runtime ready: " + env_probe)

    train_path = find_input_file({train_filename!r})
    dev_path = find_input_file("silver_dev.jsonl")
    ablation_source = {ablation_source!r}
    context_dev_path = find_input_file("silver_dev_context.jsonl") if ablation_source else None
    log(f"Inputs: train={{train_path}} dev={{dev_path}} context_dev={{context_dev_path}}")

    with TemporaryDirectory(prefix="legalner-v2-gliner-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        pkg_v2 = pkg_root / "v2"
        pkg_v2.mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")

        cfg_path = root / "train_gliner_v2.json"
        cfg_path.write_text({config_json!r}, encoding="utf-8")
        runner_path = root / "train_gliner_v2.py"
        runner_path.write_text({runner_source!r}, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        # mDeBERTa attention on ~550-subword segments fragments T4 memory; let the allocator grow segments.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        subprocess.run(
            [
                str(venv_py),
                str(runner_path),
                "--train-jsonl", str(train_path),
                "--dev-jsonl", str(dev_path),
                "--config", str(cfg_path),
                "--mode", {mode!r},
                "--context-mode", {context_mode!r},
                "--out-dir", str(OUT_DIR),
            ],
            check=True,
            env=env,
        )

        if ablation_source:
            STATUS["state"] = "context_ablation"
            save_status()
            ablation_path = root / "eval_gliner_context_ablation.py"
            ablation_path.write_text(ablation_source, encoding="utf-8")
            log("Running 5-mode context ablation + per-label threshold sweep on silver_dev (best_model)")
            subprocess.run(
                [
                    str(venv_py),
                    str(ablation_path),
                    "--model-dir", str(OUT_DIR / "best_model"),
                    "--dev-jsonl", str(context_dev_path),
                    "--config", str(cfg_path),
                    "--name", "M1-" + {mode!r},
                    "--out-dir", str(OUT_DIR / "context_ablation"),
                ],
                check=True,
                env=env,
            )

    zip_path = WORK / f"gliner_v2_{mode}_best.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("train_gliner_summary.json", "silver_dev_predictions.jsonl"):
            fp = OUT_DIR / fname
            if fp.is_file():
                zf.write(fp, arcname=fname)
        ablation_dir = OUT_DIR / "context_ablation"
        if ablation_dir.is_dir():
            for fp in sorted(ablation_dir.rglob("*")):
                if fp.is_file():
                    zf.write(fp, arcname="context_ablation/" + fp.relative_to(ablation_dir).as_posix())
        best_dir = OUT_DIR / "best_model"
        if best_dir.is_dir():
            for fp in sorted(best_dir.rglob("*")):
                if fp.is_file():
                    zf.write(fp, arcname="best_model/" + fp.relative_to(best_dir).as_posix())

    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["summary"] = json.loads((OUT_DIR / "train_gliner_summary.json").read_text(encoding="utf-8"))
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
    parser.add_argument("--silver-dataset", help="Kaggle dataset containing silver_train*.jsonl & silver_dev.jsonl")
    parser.add_argument("--distill-kernel", help="Optional Kaggle kernel slug providing silver outputs")
    parser.add_argument("--mode", default="full", choices=TRAIN_MODES)
    parser.add_argument("--context-mode", default="no_context", choices=CONTEXT_MODES)
    parser.add_argument("--config", type=Path, default=Path("configs/v2/train_gliner_v2.json"))
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100"))
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--dry-run", action="store_true", help="Build kernel bundle locally without pushing")
    parser.add_argument(
        "--skip-context-ablation",
        action="store_true",
        help="Do not run the 5-mode context ablation (needs silver_dev_context.jsonl in the dataset)",
    )
    parser.add_argument("--write-bundle", type=Path, help="With --dry-run, also copy the kernel folder here")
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
    )
    sources = {rel: (root / "src/legalner_zero" / rel).read_text(encoding="utf-8") for rel in rel_files}
    runner_source = (root / "scripts/v2/train_gliner_v2.py").read_text(encoding="utf-8")
    config_json = args.config.read_text(encoding="utf-8")
    train_filename = "silver_train_mono.jsonl" if args.mode == "mono" else "silver_train.jsonl"

    code = build_kaggle_gliner_script(
        sources,
        runner_source,
        config_json,
        mode=args.mode,
        context_mode=args.context_mode,
        train_filename=train_filename,
        ablation_source=None
        if args.skip_context_ablation
        else (root / "scripts/v2/eval_gliner_context_ablation.py").read_text(encoding="utf-8"),
    )

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_v2_train_gliner.py",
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

    with TemporaryDirectory(prefix="kaggle-v2-gliner-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            if args.write_bundle:
                args.write_bundle.mkdir(parents=True, exist_ok=True)
                for fp in folder.iterdir():
                    (args.write_bundle / fp.name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"Dry-run OK: packaged {len(code)} chars for kernel {args.kernel} (mode={args.mode})")
            return
        subprocess.run(
            [args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator],
            check=True,
        )


if __name__ == "__main__":
    main()
