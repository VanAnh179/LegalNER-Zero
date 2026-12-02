"""Submit Tier 1 (Entity-Aware Unit-level MBR) + Tier 2 (7-kind layout + 1,600t chunking)
experiment to a separate private Kaggle GPU kernel without touching locked deliverables.

Authenticates via the `KAGGLE_API_TOKEN` environment variable using Kaggle's REST API
(no local `kaggle` CLI binary required) and pushes without waiting for completion.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request
import zlib

from legalner_zero.hymt2_demo import build_glossary_index, load_glossary, plan_demo_segments
from legalner_zero.mt_mbr_chunk import extract_translation_units, pack_chunks, parse_layout_v2

EXPECTED_A1_SHA256 = "5dc305ae6c33c15a8440a4a8f9183e411004079eb737bc2da417b6a932dead81"
DEFAULT_TIER2_SAMPLES = (
    "Bat_dong_san/73",
    "Bat_dong_san/137",
    "Bat_dong_san/93",
    "Bat_dong_san/155",
    "Bat_dong_san/143",
)


def _compress_b64(obj: dict) -> str:
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def build_payload(
    *,
    baseline_path: Path,
    demo_ids_path: Path,
    t22_csv_path: Path,
    glossary_path: Path,
    vlsp_csv_path: Path | None,
    vlsp_pred_en_dir: Path | None,
    tier2_samples: tuple[str, ...],
    tier2_chunk_budget: int,
) -> tuple[dict, dict]:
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
    glossary_index = build_glossary_index(load_glossary(glossary_path))
    plans = plan_demo_segments(
        demo_ids=demo_ids,
        baseline_by_id=baseline_by_id,
        glossary_index=glossary_index,
    )

    tier2_docs: list[dict] = []
    tier2_stats: list[dict] = []
    if vlsp_csv_path is not None and vlsp_csv_path.exists():
        csv.field_size_limit(100_000_000)
        wanted = set(tier2_samples)
        rows_by_sid: dict[str, dict] = {}
        with vlsp_csv_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                sid = row.get("sample_id") or ""
                if sid in wanted:
                    rows_by_sid[sid] = row
        for sid in tier2_samples:
            if sid not in rows_by_sid:
                raise ValueError(f"Tier 2 sample_id {sid!r} not found in {vlsp_csv_path}")
            row = rows_by_sid[sid]
            vi_md = row["vietnamese_markdown"]
            en_md = row["english_markdown"]
            base_md = ""
            if vlsp_pred_en_dir is not None:
                p = vlsp_pred_en_dir / f"{sid}.md"
                if p.is_file():
                    base_md = p.read_text(encoding="utf-8")
            blocks = parse_layout_v2(vi_md)
            units = extract_translation_units(blocks)
            chunks = pack_chunks(units, budget_tokens=tier2_chunk_budget)
            tier2_docs.append(
                {
                    "sample_id": sid,
                    "domain": sid.split("/", 1)[0],
                    "vietnamese_markdown": vi_md,
                    "english_markdown": en_md,
                    "baseline_md": base_md,
                }
            )
            tier2_stats.append(
                {
                    "sample_id": sid,
                    "vi_chars": len(vi_md),
                    "units": len(units),
                    "chunks_est": len(chunks),
                    "has_baseline_md": bool(base_md),
                }
            )

    payload = {
        "demo_ids_text": demo_ids_path.read_text(encoding="utf-8"),
        "t22_csv_text": t22_csv_path.read_text(encoding="utf-8"),
        "glossary_jsonl_text": glossary_path.read_text(encoding="utf-8"),
        "baseline_all120_jsonl": baseline_path.read_text(encoding="utf-8"),
        "tier2_docs_jsonl": "\n".join(json.dumps(d, ensure_ascii=False) for d in tier2_docs)
        + ("\n" if tier2_docs else ""),
    }
    stats = {
        "tier1_triggered": sum(1 for p in plans if p["should_retranslate"]),
        "tier2_docs": tier2_stats,
        "tier2_total_units": sum(s["units"] for s in tier2_stats),
        "tier2_total_chunks_est": sum(s["chunks_est"] for s in tier2_stats),
    }
    return payload, stats


def render_kernel_script(
    *,
    sources: dict[str, str],
    payload: dict,
    expected_weights_sha256: str,
    tier1_samples: int,
    tier2_chunk_budget: int,
    tier2_mbr_samples: int,
    repetition_penalty: float,
) -> str:
    sources_b64 = _compress_b64(sources)
    payload_b64 = _compress_b64(payload)
    return f'''"""Private Kaggle GPU runner for LegalNER-Zero MT Extension (Tier 1 MBR + Tier 2 Chunked)."""
import base64
import datetime
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import zlib

WORK = Path("/kaggle/working")
OUT_DIR = WORK / "ext_mt_mbr_chunk"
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


def decompress_b64(data_b64: str) -> dict:
    raw = zlib.decompress(base64.b64decode(data_b64.encode("ascii")))
    return json.loads(raw.decode("utf-8"))


def main() -> None:
    save_status()
    log("Python " + sys.version)
    os.environ.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")

    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    pkgs_to_install = []
    try:
        import transformers as _tf
        import tokenizers as _tk
        from packaging.version import Version

        if Version(_tf.__version__) < Version("5.6") or Version(_tk.__version__) < Version("0.21"):
            pkgs_to_install.extend(["transformers>=5.8.1,<6", "tokenizers>=0.22.2", "accelerate", "safetensors"])
        else:
            log(f"Using preinstalled transformers=={{_tf.__version__}}, tokenizers=={{_tk.__version__}}")
    except Exception:
        pkgs_to_install.extend(["transformers>=5.8.1,<6", "tokenizers>=0.22.2", "accelerate", "safetensors"])

    try:
        import sacrebleu  # noqa: F401
    except Exception:
        pkgs_to_install.append("sacrebleu")

    if pkgs_to_install:
        log("Installing packages: " + " ".join(pkgs_to_install))
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", *pkgs_to_install],
            check=True,
            timeout=300,
        )

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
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

    stage = WORK / "stage"
    sources = decompress_b64({sources_b64!r})
    for rel, content in sources.items():
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    payload = decompress_b64({payload_b64!r})
    inp = stage / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    (inp / "t22_demo_20_ids.txt").write_text(payload["demo_ids_text"], encoding="utf-8")
    (inp / "t22_demo_20_ids.csv").write_text(payload["t22_csv_text"], encoding="utf-8")
    (inp / "t22_co_quan_glossary.jsonl").write_text(payload["glossary_jsonl_text"], encoding="utf-8")
    (inp / "baseline_120.jsonl").write_text(payload["baseline_all120_jsonl"], encoding="utf-8")
    tier2_docs_path = inp / "tier2_docs.jsonl"
    has_tier2 = bool(payload["tier2_docs_jsonl"].strip())
    if has_tier2:
        tier2_docs_path.write_text(payload["tier2_docs_jsonl"], encoding="utf-8")

    sys.path.insert(0, str(stage))
    spec = importlib.util.spec_from_file_location("run_mt_mbr_chunk", stage / "run_mt_mbr_chunk.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    cli_args = [
        "--baseline", str(inp / "baseline_120.jsonl"),
        "--demo-ids", str(inp / "t22_demo_20_ids.txt"),
        "--t22-csv", str(inp / "t22_demo_20_ids.csv"),
        "--glossary", str(inp / "t22_co_quan_glossary.jsonl"),
        "--out-dir", str(OUT_DIR),
        "--model-dir", str(model_dir),
        "--device", "cuda",
        "--dtype", "float16",
        "--repetition-penalty", str({repetition_penalty!r}),
        "--tier1-samples", str({tier1_samples!r}),
        "--tier2-chunk-budget", str({tier2_chunk_budget!r}),
        "--tier2-mbr-samples", str({tier2_mbr_samples!r}),
        "--expected-weights-sha256", {expected_weights_sha256!r},
    ]
    if has_tier2:
        cli_args.extend(["--tier2-docs", str(tier2_docs_path)])

    STATUS["state"] = "running_tier1_and_tier2"
    save_status()
    rc = runner.main(cli_args)
    assert rc == 0, f"run_mt_mbr_chunk exited with {{rc}}"

    zip_path = WORK / "ext_mt_mbr_chunk_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(OUT_DIR)))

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


def push_kernel_via_rest(
    *,
    token: str,
    kernel_slug: str,
    script_code: str,
    model_dataset: str,
    accelerator: str,
) -> dict:
    body = {
        "slug": kernel_slug,
        "newTitle": kernel_slug.split("/", 1)[1].replace("-", " "),
        "text": script_code,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": [model_dataset],
        "kernelDataSources": [],
        "competitionDataSources": [],
        "modelDataSources": [],
        "categoryIds": [],
        "machineShape": accelerator,
    }
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/kernels/push",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Kaggle push failed ({err.code}): {detail}") from err


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="wann179/legalner-mt-mbr-chunk-ext")
    parser.add_argument("--model-dataset", default="wann179/vlsp26-hy-a1-merged")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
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
    parser.add_argument("--vlsp-csv", type=Path, default=None)
    parser.add_argument("--vlsp-pred-en-dir", type=Path, default=None)
    parser.add_argument("--tier1-samples", type=int, default=8)
    parser.add_argument("--tier2-chunk-budget", type=int, default=1600)
    parser.add_argument("--tier2-mbr-samples", type=int, default=4)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--expected-weights-sha256", default=EXPECTED_A1_SHA256)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", args.kernel):
        parser.error("--kernel must be username/kernel-slug")

    root = Path(__file__).resolve().parents[1]
    sources = {
        "legalner_zero/__init__.py": (root / "src/legalner_zero/__init__.py").read_text(encoding="utf-8"),
        "legalner_zero/hymt2_demo.py": (root / "src/legalner_zero/hymt2_demo.py").read_text(encoding="utf-8"),
        "legalner_zero/mt_mbr_chunk.py": (root / "src/legalner_zero/mt_mbr_chunk.py").read_text(encoding="utf-8"),
        "run_mt_mbr_chunk.py": (root / "scripts/run_mt_mbr_chunk.py").read_text(encoding="utf-8"),
    }
    payload, stats = build_payload(
        baseline_path=args.baseline,
        demo_ids_path=args.demo_ids,
        t22_csv_path=args.t22_csv,
        glossary_path=args.glossary,
        vlsp_csv_path=args.vlsp_csv,
        vlsp_pred_en_dir=args.vlsp_pred_en_dir,
        tier2_samples=DEFAULT_TIER2_SAMPLES,
        tier2_chunk_budget=args.tier2_chunk_budget,
    )
    script_code = render_kernel_script(
        sources=sources,
        payload=payload,
        expected_weights_sha256=args.expected_weights_sha256,
        tier1_samples=args.tier1_samples,
        tier2_chunk_budget=args.tier2_chunk_budget,
        tier2_mbr_samples=args.tier2_mbr_samples,
        repetition_penalty=args.repetition_penalty,
    )

    info = {
        "kernel": args.kernel,
        "model_dataset": args.model_dataset,
        "accelerator": args.accelerator,
        "script_bytes": len(script_code.encode("utf-8")),
        "stats": stats,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **info}, ensure_ascii=False, indent=2))
        return 0

    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN environment variable is required to push to Kaggle")

    resp = push_kernel_via_rest(
        token=token,
        kernel_slug=args.kernel,
        script_code=script_code,
        model_dataset=args.model_dataset,
        accelerator=args.accelerator,
    )
    print(json.dumps({"pushed": True, **info, "kaggle_response": resp}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
