"""Submit the 20-segment Hy-MT2 HY_TERMS demo job to private Kaggle GPU compute.

Mounts the pre-uploaded HY-MT2-1.8B A1 merged checkpoint dataset and offline
Python 3.12 wheels dataset, embeds the deterministic code and 20-segment inputs,
and pushes a private Kaggle script kernel without waiting for completion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from legalner_zero.hymt2_demo import build_glossary_index, load_glossary, plan_demo_segments


EXPECTED_A1_SHA256 = "5dc305ae6c33c15a8440a4a8f9183e411004079eb737bc2da417b6a932dead81"


def build_payload(
    baseline_path: Path,
    demo_ids_path: Path,
    t22_csv_path: Path,
    glossary_path: Path,
) -> dict:
    baseline_rows = [
        json.loads(line)
        for line in baseline_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    baseline_by_id = {r["segment_id"]: r for r in baseline_rows}
    demo_ids = [
        line.strip()
        for line in demo_ids_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    missing = [sid for sid in demo_ids if sid not in baseline_by_id]
    if missing:
        raise ValueError(f"Missing demo segment(s) in baseline: {missing}")

    # Verify planning succeeds locally before submitting to Kaggle.
    glossary_entries = load_glossary(glossary_path)
    glossary_index = build_glossary_index(glossary_entries)
    plans = plan_demo_segments(
        demo_ids=demo_ids,
        baseline_by_id=baseline_by_id,
        glossary_index=glossary_index,
    )
    return {
        "demo_ids_text": demo_ids_path.read_text(encoding="utf-8"),
        "t22_csv_text": t22_csv_path.read_text(encoding="utf-8"),
        "glossary_jsonl_text": glossary_path.read_text(encoding="utf-8"),
        "baseline_subset_jsonl": "\n".join(
            json.dumps(baseline_by_id[sid], ensure_ascii=False) for sid in demo_ids
        )
        + "\n",
        "planned_triggered_count": sum(1 for p in plans if p["should_retranslate"]),
    }


def render_kernel_script(
    *,
    sources: dict[str, str],
    payload: dict,
    expected_weights_sha256: str,
    repetition_penalty: float,
) -> str:
    return f'''"""Private Kaggle GPU runner for LegalNER-Zero Hy-MT2 HY_TERMS 20-segment demo."""
import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

WORK = Path("/kaggle/working")
OUT_DIR = WORK / "hymt2_demo_20"
START = time.monotonic()
STATUS = {{
    "state": "initializing",
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "expected_weights_sha256": {expected_weights_sha256!r},
}}


def log(msg: str) -> None:
    print(f"[{{time.monotonic() - START:.1f}}s] {{msg}}", flush=True)


def save_status() -> None:
    path = WORK / "kernel_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_one(pattern: str) -> Path:
    hits = sorted(glob.glob(pattern, recursive=True))
    assert len(hits) == 1, f"Expected 1 match for {{pattern}}, got {{len(hits)}}: {{hits}}"
    return Path(hits[0])


def main() -> None:
    save_status()
    log("Python " + sys.version)
    os.environ.update(
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
    )

    # Ensure transformers>=5.6 and tokenizers>=0.21 for HY-MT2 tokenizer.json compatibility
    # without breaking Kaggle's preinstalled CUDA torch.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    need_install = False
    try:
        import transformers as _tf
        import tokenizers as _tk
        from packaging.version import Version

        if Version(_tf.__version__) < Version("5.6") or Version(_tk.__version__) < Version("0.21"):
            need_install = True
        else:
            log(f"Using preinstalled transformers=={{_tf.__version__}}, tokenizers=={{_tk.__version__}}")
    except Exception:
        need_install = True

    if need_install:
        log("Installing transformers>=5.8.1,<6 tokenizers>=0.22.2 accelerate safetensors")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--upgrade",
                "transformers>=5.8.1,<6",
                "tokenizers>=0.22.2",
                "accelerate",
                "safetensors",
            ],
            check=True,
            timeout=300,
        )

    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
    )
    import torch
    import transformers

    assert torch.cuda.is_available(), "CUDA GPU required for HY-MT2 FP16 inference"
    STATUS["environment"] = {{
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "transformers": transformers.__version__,
    }}
    log("Runtime ready: " + json.dumps(STATUS["environment"]))

    weights_path = find_one("/kaggle/input/**/model.safetensors")
    model_dir = weights_path.parent
    actual_sha = sha256_file(weights_path)
    if {expected_weights_sha256!r}:
        assert actual_sha == {expected_weights_sha256!r}, f"Wrong weights SHA-256: {{actual_sha}}"
    STATUS["model_dir"] = str(model_dir)
    STATUS["weights_sha256"] = actual_sha
    save_status()

    # Stage embedded code & inputs
    stage = WORK / "stage"
    pkg = stage / "legalner_zero"
    pkg.mkdir(parents=True, exist_ok=True)
    for rel, content in {sources!r}.items():
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    payload = {payload!r}
    inp = stage / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    (inp / "t22_demo_20_ids.txt").write_text(payload["demo_ids_text"], encoding="utf-8")
    (inp / "t22_demo_20_ids.csv").write_text(payload["t22_csv_text"], encoding="utf-8")
    (inp / "t22_co_quan_glossary.jsonl").write_text(payload["glossary_jsonl_text"], encoding="utf-8")
    (inp / "baseline_20.jsonl").write_text(payload["baseline_subset_jsonl"], encoding="utf-8")

    sys.path.insert(0, str(stage))
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_hymt2_demo", stage / "run_hymt2_demo.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    STATUS["state"] = "running_inference"
    save_status()
    rc = runner.main(
        [
            "--baseline", str(inp / "baseline_20.jsonl"),
            "--demo-ids", str(inp / "t22_demo_20_ids.txt"),
            "--t22-csv", str(inp / "t22_demo_20_ids.csv"),
            "--glossary", str(inp / "t22_co_quan_glossary.jsonl"),
            "--out-dir", str(OUT_DIR),
            "--model-dir", str(model_dir),
            "--device", "cuda",
            "--dtype", "float16",
            "--repetition-penalty", str({repetition_penalty!r}),
            "--expected-weights-sha256", {expected_weights_sha256!r},
        ]
    )
    assert rc == 0, f"run_hymt2_demo exited with {{rc}}"

    # Package clean handover bundle directly in /kaggle/working
    zip_path = WORK / "hymt2_demo_20_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in (
            "hint_log.jsonl",
            "retranslation_pairs_20.jsonl",
            "retranslation_pairs_20.csv",
            "run_summary.json",
        ):
            zf.write(OUT_DIR / name, arcname=name)

    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
    save_status()
    log(f"Completed in {{STATUS['total_wall_seconds']}}s; zip={{zip_path}}")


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, help="Kaggle username/kernel-slug")
    parser.add_argument("--model-dataset", required=True, help="e.g. wann179/vlsp26-hy-a1-merged")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--kaggle-bin", default="kaggle", help="Path to kaggle CLI executable")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("outputs/public_test_120_hymt2_baseline/public_test_120_hymt2_baseline.jsonl"),
    )
    parser.add_argument(
        "--demo-ids",
        type=Path,
        default=Path("data/annotations/t22_demo_hymt2/t22_demo_20_ids.txt"),
    )
    parser.add_argument(
        "--t22-csv",
        type=Path,
        default=Path("data/annotations/t22_demo_hymt2/t22_demo_20_ids.csv"),
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        default=Path("data/annotations/t22_demo_hymt2/t22_co_quan_glossary.jsonl"),
    )
    parser.add_argument("--expected-weights-sha256", default=EXPECTED_A1_SHA256)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--dry-run", action="store_true", help="Write kernel bundle locally without pushing")
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", args.kernel):
        parser.error("--kernel must be username/kernel-slug")

    root = Path(__file__).resolve().parents[1]
    sources = {
        "legalner_zero/__init__.py": (root / "src/legalner_zero/__init__.py").read_text(encoding="utf-8"),
        "legalner_zero/hymt2_demo.py": (root / "src/legalner_zero/hymt2_demo.py").read_text(encoding="utf-8"),
        "run_hymt2_demo.py": (root / "scripts/run_hymt2_demo.py").read_text(encoding="utf-8"),
    }
    payload = build_payload(args.baseline, args.demo_ids, args.t22_csv, args.glossary)
    script_code = render_kernel_script(
        sources=sources,
        payload=payload,
        expected_weights_sha256=args.expected_weights_sha256,
        repetition_penalty=args.repetition_penalty,
    )

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_hymt2_demo.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.model_dataset],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }

    with TemporaryDirectory(prefix="kaggle-hymt2-demo-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(script_code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if args.dry_run:
            print(f"Dry-run OK: kernel={args.kernel}, triggered={payload['planned_triggered_count']}/20")
            return 0
        cmd = [
            args.kaggle_bin,
            "kernels",
            "push",
            "-p",
            str(folder),
            "--accelerator",
            args.accelerator,
        ]
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
