"""Package and submit Gate 2 locked Qwen inference (M2 QLoRA or B2 14B 0-shot) to Kaggle T4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_qwen_script(
    sources: dict[str, str],
    runner_source: str,
    lock_json: str,
    *,
    system: str,
    code_ref: str,
    batch_size: int = 8,
    b2_pap_mode: str = "full_2000_first_500",
    time_budget_seconds: float = 37800.0,
) -> str:
    return f'''import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

WORK = Path("/kaggle/working")
SYSTEM = {system!r}
OUT_DIR = WORK / f"g2_qwen_{{SYSTEM.lower()}}"
START = time.monotonic()
CODE_REF = {code_ref!r}
LOCK = json.loads({lock_json!r})
STATUS = {{
    "state": "initializing",
    "system": SYSTEM,
    "code_ref": CODE_REF,
    "lock_version": LOCK["version"],
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}}


def log(msg: str) -> None:
    print(f"[{{time.monotonic() - START:.1f}}s] {{msg}}", flush=True)


def save_status() -> None:
    path = WORK / "kaggle_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_eval_inputs_dir() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/tier_a_dev40.jsonl", recursive=True))
    assert hits, "Could not locate tier_a_dev40.jsonl under /kaggle/input"
    return Path(hits[0]).parent


def locate_m2_adapter_dir() -> Path:
    expected_sha = LOCK["systems"]["M2"]["adapter"]["adapter_model_sha256"]
    # First check unpacked best_adapter directory in attached kernel output.
    for hit in sorted(glob.glob("/kaggle/input/**/best_adapter/adapter_model.safetensors", recursive=True)):
        p = Path(hit)
        if sha256(p) == expected_sha:
            return p.parent
    # Fallback: unpack best_adapter/ from gollie_qlora_bundle.zip or handover zip.
    for zhit in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True)):
        zp = Path(zhit)
        with zipfile.ZipFile(zp) as zf:
            members = [n for n in zf.namelist() if n.startswith("best_adapter/")]
            if not members:
                continue
            target = Path("/tmp/m2_locked_adapter")
            zf.extractall(target, members=members)
            sf = target / "best_adapter" / "adapter_model.safetensors"
            if sf.is_file() and sha256(sf) == expected_sha:
                return target / "best_adapter"
    raise FileNotFoundError(f"Could not locate locked M2 best_adapter with sha256={{expected_sha}}")


def main() -> None:
    save_status()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    log("Installing transformers<5, accelerate, bitsandbytes, peft (preserving Kaggle CUDA torch)")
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

    assert torch.cuda.is_available(), "CUDA GPU required for locked Qwen Gate 2 inference"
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
    STATUS["state"] = "running"
    save_status()
    log("Runtime ready: " + json.dumps(STATUS["environment"]))

    inputs_dir = locate_eval_inputs_dir()
    log(f"Eval inputs dir: {{inputs_dir}}")
    adapter_dir = locate_m2_adapter_dir() if SYSTEM == "M2" else None
    if adapter_dir is not None:
        log(f"Verified locked M2 adapter dir: {{adapter_dir}}")

    with TemporaryDirectory(prefix="legalner-v2-g2-qwen-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        (pkg_root / "v2").mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")

        lock_path = root / "locked_eval_g2.json"
        lock_path.write_text({lock_json!r}, encoding="utf-8")
        runner_path = root / "infer_locked_g2_qwen.py"
        runner_path.write_text({runner_source!r}, encoding="utf-8")

        cmd = [
            sys.executable,
            str(runner_path),
            "--lock", str(lock_path),
            "--inputs-dir", str(inputs_dir),
            "--system", SYSTEM,
            "--out-dir", str(OUT_DIR),
            "--batch-size", str({int(batch_size)}),
            "--b2-pap-mode", {b2_pap_mode!r},
            "--time-budget-seconds", str({float(time_budget_seconds)}),
            "--code-ref", CODE_REF,
        ]
        if adapter_dir is not None:
            cmd.extend(["--adapter-dir", str(adapter_dir)])

        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        subprocess.run(cmd, check=True, env=env)

    zip_path = WORK / f"g2_qwen_{{SYSTEM.lower()}}_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(OUT_DIR).as_posix())

    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["manifest"] = json.loads((OUT_DIR / "run_manifest.json").read_text(encoding="utf-8"))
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
    parser.add_argument("--system", required=True, choices=("M2", "B2"))
    parser.add_argument("--eval-inputs-dataset", required=True, help="Kaggle dataset holding label-free g2_eval_inputs")
    parser.add_argument("--m2-adapter-kernel", help="Kaggle kernel output containing locked M2 best_adapter")
    parser.add_argument("--m2-adapter-dataset", help="Alternative Kaggle dataset containing locked M2 best_adapter")
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--b2-pap-mode", choices=("stratified_500", "full_2000_first_500"), default="full_2000_first_500")
    parser.add_argument("--time-budget-seconds", type=float, default=37800.0)
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100"))
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--dry-run", action="store_true", help="Build and syntax-check kernel script without pushing")
    args = parser.parse_args(argv)

    if args.system == "M2" and not (args.m2_adapter_kernel or args.m2_adapter_dataset):
        parser.error("M2 requires --m2-adapter-kernel or --m2-adapter-dataset")

    for arg_name, val in (
        ("--kernel", args.kernel),
        ("--eval-inputs-dataset", args.eval_inputs_dataset),
        ("--m2-adapter-kernel", args.m2_adapter_kernel),
        ("--m2-adapter-dataset", args.m2_adapter_dataset),
    ):
        if val and not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", val):
            parser.error(f"{arg_name} must be username/slug")

    root = Path(__file__).resolve().parents[2]
    try:
        code_ref = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        code_ref = "unknown"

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
        "v2/locked_eval.py",
    )
    sources = {rel: (root / "src/legalner_zero" / rel).read_text(encoding="utf-8") for rel in rel_files}
    runner_source = (root / "scripts/v2/infer_locked_g2_qwen.py").read_text(encoding="utf-8")
    lock_json = args.lock.read_text(encoding="utf-8")

    code = build_kaggle_qwen_script(
        sources,
        runner_source,
        lock_json,
        system=args.system,
        code_ref=code_ref,
        batch_size=args.batch_size,
        b2_pap_mode=args.b2_pap_mode,
        time_budget_seconds=args.time_budget_seconds,
    )
    compile(code, f"<kaggle_g2_qwen_{args.system}>", "exec")

    dataset_sources = [args.eval_inputs_dataset]
    if args.m2_adapter_dataset:
        dataset_sources.append(args.m2_adapter_dataset)
    kernel_sources = [args.m2_adapter_kernel] if args.m2_adapter_kernel else []

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": f"run_kaggle_g2_qwen_{args.system.lower()}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": dataset_sources,
        "kernel_sources": kernel_sources,
        "competition_sources": [],
        "model_sources": [],
    }

    with TemporaryDirectory(prefix=f"kaggle-g2-qwen-{args.system.lower()}-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            print(f"Dry-run OK: packaged {len(code)} chars for kernel {args.kernel} (system={args.system}, ref={code_ref})")
            return
        subprocess.run(
            [args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator],
            check=True,
        )


if __name__ == "__main__":
    main()
