"""Package and submit the v2 0-shot Qwen2.5-7B-Instruct Tri-View distillation job to Kaggle GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_script(
    sources: dict[str, str],
    runner_source: str,
    config_json: str,
    dataset_slug: str,
    *,
    batch_size: int = 4,
) -> str:
    dataset_folder = dataset_slug.split("/", 1)[1]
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
OUT_DIR = WORK / "silver_distilled"
START = time.monotonic()
STATUS = {{
    "state": "initializing",
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "dataset_slug": {dataset_slug!r},
    "batch_size": {batch_size!r},
}}


def log(msg: str) -> None:
    print(f"[{{time.monotonic() - START:.1f}}s] {{msg}}", flush=True)


def save_status() -> None:
    path = WORK / "kaggle_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def find_input_file(filename: str) -> Path:
    direct = Path("/kaggle/input") / {dataset_folder!r} / filename
    if direct.is_file():
        return direct
    hits = sorted(glob.glob(f"/kaggle/input/**/{{filename}}", recursive=True))
    assert hits, f"Could not locate {{filename}} under /kaggle/input"
    return Path(hits[0])


def main() -> None:
    save_status()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    log("Installing transformers, accelerate, bitsandbytes (preserving Kaggle CUDA torch)")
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
        ],
        check=True,
        timeout=600,
    )

    import bitsandbytes as bnb
    import torch
    import transformers

    assert torch.cuda.is_available(), "CUDA GPU required for 4-bit Qwen2.5-7B-Instruct distillation"
    STATUS["environment"] = {{
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "transformers": transformers.__version__,
        "bitsandbytes": getattr(bnb, "__version__", "unknown"),
    }}
    STATUS["state"] = "running_distillation"
    save_status()
    log("Runtime ready: " + json.dumps(STATUS["environment"]))

    train_cands = find_input_file("silver_train_candidates.jsonl")
    dev_cands = find_input_file("silver_dev_candidates.jsonl")
    log(f"Found inputs: train={{train_cands}} dev={{dev_cands}}")

    with TemporaryDirectory(prefix="legalner-v2-") as directory:
        root = Path(directory)
        pkg = root / "legalner_zero" / "v2"
        pkg.mkdir(parents=True)
        (root / "legalner_zero" / "__init__.py").write_text("", encoding="utf-8")
        for name, src in {sources!r}.items():
            if name == "structure.py":
                (root / "legalner_zero" / name).write_text(src, encoding="utf-8")
            else:
                (pkg / name).write_text(src, encoding="utf-8")

        cfg_path = root / "distill_qwen7b_0shot.json"
        cfg_path.write_text({config_json!r}, encoding="utf-8")
        runner_path = root / "run_view1_teacher_qwen7b.py"
        runner_path.write_text({runner_source!r}, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        subprocess.run(
            [
                sys.executable,
                str(runner_path),
                "--train-candidates", str(train_cands),
                "--dev-candidates", str(dev_cands),
                "--config", str(cfg_path),
                "--out-dir", str(OUT_DIR),
                "--batch-size", str({batch_size!r}),
            ],
            check=True,
            env=env,
        )

    zip_path = WORK / "silver_distilled_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.glob("*")):
            if p.is_file():
                zf.write(p, arcname=p.name)

    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["summary"] = json.loads((OUT_DIR / "distill_summary.json").read_text(encoding="utf-8"))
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
    parser.add_argument("--candidates-dataset", required=True, help="Kaggle dataset containing silver_*_candidates.jsonl")
    parser.add_argument("--config", type=Path, default=Path("configs/v2/distill_qwen7b_0shot.json"))
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=None, help="Optional Kaggle timeout in seconds (default: platform max)")
    parser.add_argument("--kaggle-bin", default="kaggle", help="Path to kaggle CLI executable")
    parser.add_argument("--dry-run", action="store_true", help="Build kernel bundle locally without pushing to Kaggle")
    args = parser.parse_args(argv)

    for arg_name, val in (("--kernel", args.kernel), ("--candidates-dataset", args.candidates_dataset)):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", val):
            parser.error(f"{arg_name} must be username/slug")

    root = Path(__file__).resolve().parents[2]
    v2_names = (
        "__init__.py",
        "structure_v2.py",
        "selective_context.py",
        "guideline_schema.py",
        "guideline_verifier.py",
        "data_prep.py",
    )
    sources = {"structure.py": (root / "src/legalner_zero/structure.py").read_text(encoding="utf-8")}
    for name in v2_names:
        sources[name] = (root / "src/legalner_zero/v2" / name).read_text(encoding="utf-8")

    runner_source = (root / "scripts/v2/run_view1_teacher_qwen7b.py").read_text(encoding="utf-8")
    config_json = args.config.read_text(encoding="utf-8")
    code = build_kaggle_script(
        sources,
        runner_source,
        config_json,
        args.candidates_dataset,
        batch_size=args.batch_size,
    )

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_v2_distill.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.candidates_dataset],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }

    with TemporaryDirectory(prefix="kaggle-v2-distill-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            print(f"Dry-run OK: packaged {len(code)} chars for kernel {args.kernel}")
            return
        cmd = [args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator]
        if args.timeout is not None:
            cmd.extend(["--timeout", str(args.timeout)])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
