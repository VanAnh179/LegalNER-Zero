"""Submit combined fast T4 kernel for T58(4a) M1-full lowercase stress test (dev40+test120) and T61 M1-full NER on 9 VLSP public test docs (1,403 segments)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_t58_t61_m1_script(
    sources: dict[str, str],
    train_gliner_source: str,
    lock_json: str,
    *,
    code_ref: str,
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
OUT_DIR = WORK / "t58_t61_m1"
VENV_DIR = Path("/tmp/.venv_gliner_pb7")
START = time.monotonic()
CODE_REF = {code_ref!r}
LOCK = json.loads({lock_json!r})
STATUS = {{
    "state": "initializing",
    "task": "T58_4a_lowercase_and_T61_VLSP1403_M1full",
    "code_ref": CODE_REF,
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
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_input(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{{name}}", recursive=True))
    assert hits, f"Could not find {{name}} under /kaggle/input"
    return Path(hits[0])


def bootstrap_venv() -> Path:
    if not VENV_DIR.exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(VENV_DIR)], check=True)
    venv_py = VENV_DIR / "bin" / "python"
    pip = [sys.executable, "-m", "pip", "--python", str(venv_py), "install", "--quiet"]
    subprocess.run(pip + ["--ignore-installed", "protobuf>=7.0,<8"], check=True, timeout=300)
    subprocess.run(pip + ["gliner==0.2.30", "sentencepiece", "protobuf>=7.0,<8"], check=True, timeout=600)
    return venv_py


def unpack_m1_full() -> Path:
    sys_cfg = LOCK["systems"]["M1-full"]
    zpath = find_input("gliner_v2_full_best.zip")
    assert sha256(zpath) == sys_cfg["checkpoint"]["zip_sha256"], "gliner_v2_full_best.zip SHA mismatch"
    target = Path("/tmp/m1_full")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(target, members=[n for n in zf.namelist() if n.startswith("best_model/")])
    model_dir = target / "best_model"
    assert sha256(model_dir / "pytorch_model.bin") == sys_cfg["checkpoint"]["pytorch_model_sha256"], "pytorch_model.bin SHA mismatch"
    return model_dir


RUNNER_CODE = r"""
import json
from pathlib import Path
from time import perf_counter
import sys
import torch
from gliner import GLiNER

sys.path.insert(0, sys.argv[1])
from legalner_zero.v2.gliner_training import get_label_maps
from legalner_zero.v2.locked_eval import read_jsonl, sha256_file, write_jsonl, write_sha256sums
from legalner_zero.v2.score_extended import check_file
from train_gliner_v2 import _predict_row_with_context

model_dir = Path(sys.argv[2])
dev40_path = Path(sys.argv[3])
test120_path = Path(sys.argv[4])
pub1403_path = Path(sys.argv[5])
out_dir = Path(sys.argv[6])
out_dir.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GLiNER.from_pretrained(str(model_dir))
model.to(device)
model.eval()

label_to_text, text_to_label = get_label_maps("en_desc")
labels = list(label_to_text.values())
taus = {{"CO_QUAN": 0.60, "VAN_BAN": 0.45}}
floor = 0.25

def run_split(rows, *, lowercase=False):
    t0 = perf_counter()
    preds = []
    for r in rows:
        txt = r["text"].lower() if lowercase else r["text"]
        row_in = dict(r, text=txt)
        scored = _predict_row_with_context(model, row_in, labels, text_to_label, context_mode="no_context", min_threshold=floor)
        kept = sorted(
            (p for p in scored if p["score"] >= taus[p["label"]]),
            key=lambda p: (p["start"], p["end"], p["label"]),
        )
        # Verify exact offsets on the text that was fed to the model
        for p in kept:
            assert txt[p["start"]:p["end"]] == p["text"]
        preds.append({{
            "segment_id": r["segment_id"],
            "sample_id": r.get("sample_id", ""),
            "domain": r.get("domain", ""),
            "section_id": r.get("section_id", ""),
            "kind": r.get("kind", ""),
            "heading": r.get("heading", ""),
            "text": txt,
            "entities": kept,
        }})
    dt = round(perf_counter() - t0, 3)
    return preds, dt

dev40 = read_jsonl(dev40_path)
test120 = read_jsonl(test120_path)
pub1403 = read_jsonl(pub1403_path)

# 1. T58(4a): M1-full on original & lowercase dev40 + test120
dev40_orig, dt_d_o = run_split(dev40, lowercase=False)
dev40_low, dt_d_l = run_split(dev40, lowercase=True)
test120_orig, dt_t_o = run_split(test120, lowercase=False)
test120_low, dt_t_l = run_split(test120, lowercase=True)

# 2. T61: M1-full on all 1,403 VLSP public_test segments (9 documents)
pub1403_preds, dt_pub = run_split(pub1403, lowercase=False)

# Cross-check 120/120 exact entity match between pub1403 and test120_orig
pub_by_id = {{r["segment_id"]: r["entities"] for r in pub1403_preds}}
mismatches = 0
for r in test120_orig:
    a = [(e["start"], e["end"], e["label"]) for e in r["entities"]]
    b = [(e["start"], e["end"], e["label"]) for e in pub_by_id[r["segment_id"]]]
    if a != b:
        mismatches += 1
assert mismatches == 0, f"test120 vs pub1403 mismatch count={{mismatches}}"

files = {{
    "t58_lowercase/M1-full__dev40__orig.jsonl": dev40_orig,
    "t58_lowercase/M1-full__dev40__lower.jsonl": dev40_low,
    "t58_lowercase/M1-full__test120__orig.jsonl": test120_orig,
    "t58_lowercase/M1-full__test120__lower.jsonl": test120_low,
    "t61_vlsp_public_test_1403/M1-full__vlsp_public_test_1403.jsonl": pub1403_preds,
}}
for rel, data in files.items():
    p = out_dir / rel
    write_jsonl(p, data)
    chk = check_file(p)
    assert not chk["problems"], f"check_file failed on {{rel}}: {{chk['problems']}}"

summary = {{
    "device": str(device),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "m1_full_pytorch_sha256": sha256_file(model_dir / "pytorch_model.bin"),
    "pub1403_input_sha256": sha256_file(pub1403_path),
    "test120_vs_pub1403_exact_mismatches": mismatches,
    "counts": {{
        "dev40_orig_ents": sum(len(r["entities"]) for r in dev40_orig),
        "dev40_lower_ents": sum(len(r["entities"]) for r in dev40_low),
        "test120_orig_ents": sum(len(r["entities"]) for r in test120_orig),
        "test120_lower_ents": sum(len(r["entities"]) for r in test120_low),
        "pub1403_rows": len(pub1403_preds),
        "pub1403_ents_total": sum(len(r["entities"]) for r in pub1403_preds),
        "pub1403_co_quan": sum(1 for r in pub1403_preds for e in r["entities"] if e["label"] == "CO_QUAN"),
        "pub1403_van_ban": sum(1 for r in pub1403_preds for e in r["entities"] if e["label"] == "VAN_BAN"),
    }},
    "seconds": {{
        "dev40_orig": dt_d_o, "dev40_lower": dt_d_l,
        "test120_orig": dt_t_o, "test120_lower": dt_t_l,
        "pub1403": dt_pub,
    }},
}}
(out_dir / "t58_t61_m1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
write_sha256sums(out_dir)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
"""


def main() -> None:
    save_status()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    venv_py = bootstrap_venv()
    log("Isolated gliner==0.2.30 + protobuf>=7 venv ready")
    model_dir = unpack_m1_full()
    log(f"Verified locked M1-full checkpoint at {{model_dir}}")

    dev40_path = find_input("tier_a_dev40.jsonl")
    test120_path = find_input("tier_a_test120.jsonl")
    pub1403_path = find_input("public_test_segments_1403.jsonl")
    assert sha256(dev40_path) == LOCK["eval_inputs"]["tier_a"]["dev40"]["sha256"]
    assert sha256(test120_path) == LOCK["eval_inputs"]["tier_a"]["test120"]["sha256"]

    with TemporaryDirectory(prefix="legalner-t58-t61-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        (pkg_root / "v2").mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")
        (root / "train_gliner_v2.py").write_text({train_gliner_source!r}, encoding="utf-8")
        runner = root / "run_worker.py"
        runner.write_text(RUNNER_CODE, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        subprocess.run(
            [str(venv_py), str(runner), directory, str(model_dir), str(dev40_path), str(test120_path), str(pub1403_path), str(OUT_DIR)],
            check=True,
            env=env,
        )

    STATUS["state"] = "completed"
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["summary"] = json.loads((OUT_DIR / "t58_t61_m1_summary.json").read_text(encoding="utf-8"))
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
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--eval-inputs-dataset", required=True)
    parser.add_argument("--pub1403-dataset", required=True)
    parser.add_argument("--m1-full-kernel", default="pengunins/legalner-v2-m1-full")
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    code_ref = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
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
        "v2/locked_eval.py",
    )
    sources = {rel: (root / "src/legalner_zero" / rel).read_text(encoding="utf-8") for rel in rel_files}
    train_gliner_source = (root / "scripts/v2/train_gliner_v2.py").read_text(encoding="utf-8")
    lock_json = args.lock.read_text(encoding="utf-8")
    code = build_kaggle_t58_t61_m1_script(sources, train_gliner_source, lock_json, code_ref=code_ref)
    compile(code, "<kaggle_t58_t61_m1>", "exec")

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_t58_t61_m1.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.eval_inputs_dataset, args.pub1403_dataset],
        "kernel_sources": [args.m1_full_kernel],
        "competition_sources": [],
        "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-t58-t61-m1-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            print(f"Dry-run OK: packaged {len(code)} chars for {args.kernel}")
            return
        subprocess.run(
            [args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator],
            check=True,
        )


if __name__ == "__main__":
    main()
