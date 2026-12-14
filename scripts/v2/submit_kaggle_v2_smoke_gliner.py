"""Package and submit the T41 GLiNER vs GLiNER2 smoke benchmark on silver_dev.jsonl to Kaggle GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_smoke_script(
    score_source: str,
    runner_source: str,
    *,
    threshold: float = 0.5,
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

WORK = Path("/kaggle/working")
START = time.monotonic()
STATUS = {{
    "state": "initializing",
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "threshold": {threshold!r},
}}


def log(msg: str) -> None:
    print(f"[{{time.monotonic() - START:.1f}}s] {{msg}}", flush=True)


def save_status() -> None:
    path = WORK / "kaggle_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def find_silver_dev() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/silver_dev.jsonl", recursive=True))
    assert hits, "Could not locate silver_dev.jsonl under /kaggle/input"
    return Path(hits[0])


def main() -> None:
    save_status()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch

    STATUS["environment"] = {{
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }}
    save_status()
    log("Runtime: " + json.dumps(STATUS["environment"]))

    silver_dev = find_silver_dev()
    log(f"Found silver_dev: {{silver_dev}}")

    with TemporaryDirectory(prefix="legalner-v2-smoke-") as directory:
        root = Path(directory)
        pkg = root / "legalner_zero"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "score.py").write_text({score_source!r}, encoding="utf-8")
        runner_path = root / "smoke_test_gliner_silver_dev.py"
        runner_path.write_text({runner_source!r}, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        part_m1 = root / "part_gliner_multi.json"
        part_m2 = root / "part_gliner2_base.json"

        # Run model 1 (gliner) and model 2 (gliner2) sequentially to avoid dependency clashes.
        STATUS["state"] = "running_gliner_multi"
        save_status()
        log("Installing gliner for urchade/gliner_multi-v2.1")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gliner"], check=True, timeout=600)
        subprocess.run(
            [
                sys.executable,
                str(runner_path),
                "--silver-dev", str(silver_dev),
                "--models", "urchade/gliner_multi-v2.1",
                "--threshold", str({threshold!r}),
                "--out", str(part_m1),
            ],
            check=True,
            env=env,
        )

        STATUS["state"] = "running_gliner2_base"
        save_status()
        log("Installing gliner2 for fastino/gliner2-base-v1")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gliner2"], check=True, timeout=600)
        subprocess.run(
            [
                sys.executable,
                str(runner_path),
                "--silver-dev", str(silver_dev),
                "--models", "fastino/gliner2-base-v1",
                "--threshold", str({threshold!r}),
                "--out", str(part_m2),
            ],
            check=True,
            env=env,
        )

        out_json = WORK / "smoke_gliner_silver_dev.json"
        subprocess.run(
            [
                sys.executable,
                str(runner_path),
                "--silver-dev", str(silver_dev),
                "--threshold", str({threshold!r}),
                "--merge-inputs", str(part_m1), str(part_m2),
                "--out", str(out_json),
            ],
            check=True,
            env=env,
        )

    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["result"] = json.loads((WORK / "smoke_gliner_silver_dev.json").read_text(encoding="utf-8"))
    save_status()
    log(f"Completed in {{STATUS['total_wall_seconds']}}s")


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
    parser.add_argument("--distill-kernel", help="T40 Kaggle kernel slug providing silver_dev.jsonl via kernel_sources")
    parser.add_argument("--silver-dev-dataset", help="Optional Kaggle dataset slug containing silver_dev.jsonl")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100", "none"))
    parser.add_argument("--kaggle-bin", default="kaggle", help="Path to kaggle CLI executable")
    parser.add_argument("--dry-run", action="store_true", help="Build kernel bundle locally without pushing")
    args = parser.parse_args(argv)

    if not args.distill_kernel and not args.silver_dev_dataset:
        parser.error("Specify either --distill-kernel or --silver-dev-dataset")
    for arg_name, val in (
        ("--kernel", args.kernel),
        ("--distill-kernel", args.distill_kernel),
        ("--silver-dev-dataset", args.silver_dev_dataset),
    ):
        if val and not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", val):
            parser.error(f"{arg_name} must be username/slug")

    root = Path(__file__).resolve().parents[2]
    score_source = (root / "src/legalner_zero/score.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/v2/smoke_test_gliner_silver_dev.py").read_text(encoding="utf-8")
    code = build_kaggle_smoke_script(score_source, runner_source, threshold=args.threshold)

    use_gpu = args.accelerator != "none"
    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_v2_smoke_gliner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": use_gpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.silver_dev_dataset] if args.silver_dev_dataset else [],
        "kernel_sources": [args.distill_kernel] if args.distill_kernel else [],
        "competition_sources": [],
        "model_sources": [],
    }

    with TemporaryDirectory(prefix="kaggle-v2-smoke-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            print(f"Dry-run OK: packaged {len(code)} chars for kernel {args.kernel}")
            return
        cmd = [args.kaggle_bin, "kernels", "push", "-p", str(folder)]
        if use_gpu:
            cmd.extend(["--accelerator", args.accelerator])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
