"""Submit T59 conditional extension to Kaggle T4: M1-case-aug (GLiNER + 25% lowercase augmentation, pure 0-0-0).

Trains on locked silver_train.jsonl (5c0937cfc188) + 25% lowercase copies, selects epoch & thresholds on
silver_dev (original + lowercase, N_val_human=0), and runs 1x locked inference on dev40/test120 (orig & lower),
PAP_NER 2,000, PAP_NER mt_200, and IntLawNER 605. Tagged cleanly as an extension separate from locked g2-v1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_t59_script(
    sources: dict[str, str],
    train_gliner_source: str,
    config_json: str,
    lock_json: str,
    *,
    code_ref: str,
    lowercase_ratio: float = 0.25,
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
OUT_DIR = WORK / "t59_m1_case_aug"
VENV_DIR = Path("/tmp/.venv_gliner_pb7")
START = time.monotonic()
CODE_REF = {code_ref!r}
LOCK = json.loads({lock_json!r})
LOWERCASE_RATIO = {float(lowercase_ratio)}
STATUS = {{
    "state": "initializing",
    "task": "T59_M1_case_aug",
    "extension_separate_from_g2_v1": True,
    "lowercase_ratio": LOWERCASE_RATIO,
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
    assert hits, f"Missing {{name}} under /kaggle/input"
    return Path(hits[0])


def bootstrap_venv() -> Path:
    if not VENV_DIR.exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(VENV_DIR)], check=True)
    venv_py = VENV_DIR / "bin" / "python"
    pip = [sys.executable, "-m", "pip", "--python", str(venv_py), "install", "--quiet"]
    subprocess.run(pip + ["--ignore-installed", "protobuf>=7.0,<8"], check=True, timeout=300)
    subprocess.run(pip + ["gliner==0.2.30", "sentencepiece", "protobuf>=7.0,<8"], check=True, timeout=600)
    return venv_py


WORKER_CODE = r"""
import json
from pathlib import Path
from time import perf_counter
import sys
import torch
from gliner import GLiNER

sys.path.insert(0, sys.argv[1])
from legalner_zero.v2.gliner_training import augment_rows_with_lowercase, get_label_maps, verify_not_human_eval_split
from legalner_zero.v2.locked_eval import load_locked_config, read_jsonl, sha256_file, verify_inputs, write_jsonl, write_sha256sums
from legalner_zero.v2.score_extended import check_file
from train_gliner_v2 import _predict_row_with_context, train_gliner

train_path = Path(sys.argv[2])
dev_path = Path(sys.argv[3])
eval_inputs_dir = Path(sys.argv[4])
cfg_path = Path(sys.argv[5])
lock_path = Path(sys.argv[6])
out_dir = Path(sys.argv[7])
ratio = float(sys.argv[8])

config = json.loads(cfg_path.read_text(encoding="utf-8"))
lock = load_locked_config(lock_path)
assert sha256_file(train_path) == lock["selection_data"]["silver_train.jsonl"], "silver_train SHA mismatch"
assert sha256_file(dev_path) == lock["selection_data"]["silver_dev.jsonl"], "silver_dev SHA mismatch"

train_rows = read_jsonl(train_path)
dev_rows = read_jsonl(dev_path)
verify_not_human_eval_split(train_path, train_rows)
verify_not_human_eval_split(dev_path, dev_rows)

aug_train, train_aug_stats = augment_rows_with_lowercase(train_rows, ratio=ratio, seed=int(config["seed"]))
# Select epoch & thresholds on combined original + lowercase silver_dev (still 100% silver, N_val_human=0).
aug_dev, dev_aug_stats = augment_rows_with_lowercase(dev_rows, ratio=1.0, seed=int(config["seed"]))

model_out = out_dir / "model"
train_summary = train_gliner(
    aug_train,
    aug_dev,
    config,
    model_out,
    mode="full",
    context_mode="no_context",
    dry_run=False,
    input_sha256={{"silver_train": sha256_file(train_path), "silver_dev": sha256_file(dev_path)}},
)
train_summary["lowercase_aug_train"] = train_aug_stats
train_summary["lowercase_aug_dev"] = dev_aug_stats
train_summary["extension_separate_from_g2_v1"] = True
(model_out / "train_gliner_summary.json").write_text(json.dumps(train_summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

# Locked 1x inference on all evaluation tiers using best_model + tuned silver_dev thresholds.
best_dir = model_out / "best_model"
taus = train_summary["best_thresholds"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GLiNER.from_pretrained(str(best_dir))
model.to(device)
model.eval()

label_to_text, text_to_label = get_label_maps(config.get("label_style", "en_desc"))
labels = list(label_to_text.values())
floor = min(0.25, *taus.values())
eval_rows = verify_inputs(lock, eval_inputs_dir)

def infer_rows(rows, *, lowercase=False):
    t0 = perf_counter()
    preds = []
    for r in rows:
        txt = r["text"].lower() if lowercase else r["text"]
        scored = _predict_row_with_context(model, dict(r, text=txt), labels, text_to_label, context_mode="no_context", min_threshold=floor)
        kept = sorted(
            (p for p in scored if p["score"] >= taus[p["label"]]),
            key=lambda p: (p["start"], p["end"], p["label"]),
        )
        for p in kept:
            assert txt[p["start"]:p["end"]] == p["text"]
        preds.append({{"segment_id": r["segment_id"], "text": txt, "entities": kept}})
    return preds, round(perf_counter() - t0, 3)

plan = [
    ("tier_a", "dev40", False),
    ("tier_a", "dev40_lower", True),
    ("tier_a", "test120", False),
    ("tier_a", "test120_lower", True),
    ("tier_b", "pap_ner_test_2000", False),
    ("tier_b", "pap_ner_mt_200", False),
    ("tier_c", "intlawner_test", False),
]
infer_log = []
pred_root = out_dir / "predictions"
for tier, name, is_low in plan:
    src_name = name.replace("_lower", "")
    preds, dt = infer_rows(eval_rows[src_name], lowercase=is_low)
    dest = pred_root / tier / name / "M1-case-aug__no_context.jsonl"
    write_jsonl(dest, preds)
    chk = check_file(dest)
    assert not chk["problems"], f"check_file error {{name}}: {{chk['problems']}}"
    infer_log.append({{
        "tier": tier, "input": name, "rows": len(preds),
        "entities": sum(len(r["entities"]) for r in preds),
        "seconds": dt, "ms_per_row": round(1000.0 * dt / len(preds), 1),
    }})

manifest = {{
    "task": "T59_M1_case_aug",
    "extension_separate_from_g2_v1": True,
    "best_epoch": train_summary["best_epoch"],
    "best_thresholds": taus,
    "best_silver_dev_exact_f1": train_summary["best_silver_dev_exact_f1"],
    "pytorch_model_sha256": sha256_file(best_dir / "pytorch_model.bin"),
    "lowercase_aug_train": train_aug_stats,
    "lowercase_aug_dev": dev_aug_stats,
    "inference": infer_log,
}}
(out_dir / "t59_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
write_sha256sums(pred_root)
print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
"""


def main() -> None:
    save_status()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    venv_py = bootstrap_venv()
    log("Isolated gliner==0.2.30 + protobuf>=7 venv ready")

    train_path = find_input("silver_train.jsonl")
    dev_path = find_input("silver_dev.jsonl")
    eval_inputs_dir = find_input("tier_a_dev40.jsonl").parent

    with TemporaryDirectory(prefix="legalner-t59-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        (pkg_root / "v2").mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")
        (root / "train_gliner_v2.py").write_text({train_gliner_source!r}, encoding="utf-8")
        cfg_path = root / "train_gliner_v2.json"
        cfg_path.write_text({config_json!r}, encoding="utf-8")
        lock_path = root / "locked_eval_g2.json"
        lock_path.write_text({lock_json!r}, encoding="utf-8")
        worker = root / "run_t59_worker.py"
        worker.write_text(WORKER_CODE, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        subprocess.run(
            [str(venv_py), str(worker), directory, str(train_path), str(dev_path), str(eval_inputs_dir), str(cfg_path), str(lock_path), str(OUT_DIR), str(LOWERCASE_RATIO)],
            check=True,
            env=env,
        )

    # Zip best_model cleanly for T60/T61 reuse while removing duplicate intermediate epoch checkpoints to save disk.
    best_zip = WORK / "gliner_v2_case_aug_best.zip"
    best_dir = OUT_DIR / "model" / "best_model"
    with zipfile.ZipFile(best_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(best_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname="best_model/" + fp.relative_to(best_dir).as_posix())
    import shutil
    for ckpt in sorted((OUT_DIR / "model").glob("checkpoint_epoch_*")):
        if ckpt.is_dir():
            shutil.rmtree(ckpt)

    STATUS["state"] = "completed"
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["best_zip_sha256"] = sha256(best_zip)
    STATUS["manifest"] = json.loads((OUT_DIR / "t59_manifest.json").read_text(encoding="utf-8"))
    save_status()
    log(f"Completed T59 in {{STATUS['total_wall_seconds']}}s -> {{best_zip}}")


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
    parser.add_argument("--silver-dataset", required=True)
    parser.add_argument("--eval-inputs-dataset", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v2/train_gliner_v2.json"))
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--lowercase-ratio", type=float, default=0.25)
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
    code = build_kaggle_t59_script(
        sources,
        train_gliner_source,
        args.config.read_text(encoding="utf-8"),
        args.lock.read_text(encoding="utf-8"),
        code_ref=code_ref,
        lowercase_ratio=args.lowercase_ratio,
    )
    compile(code, "<kaggle_t59_m1_case_aug>", "exec")

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_t59_m1_case_aug.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.silver_dataset, args.eval_inputs_dataset],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-t59-") as directory:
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
