"""Push a Kaggle GPU kernel that runs build_bilingual_labels.py on the whole VLSP data (both directions).

Inputs on Kaggle:
- the M1 checkpoint from the T48 kernel output (kernel_sources, gliner_v2_full_best.zip);
- a private dataset holding en-vi-train.csv, alignment_review.jsonl, en-vi-public_test.csv, private_test_input.csv
  (create it once with --create-dataset; it stays private);
- LaBSE from the Hugging Face hub (internet on).
The legalner_zero modules the runner needs are embedded in the kernel. GLiNER 0.2.30 runs in an isolated venv with
protobuf>=7 (as in T48). Outputs (gzip) land in /kaggle/working/bilingual_labels/.
Never print or log the Kaggle token.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
MODULES = ("__init__.py", "score.py", "v2/__init__.py", "v2/bilingual_labels.py", "v2/bitext_align.py",
           "v2/en_span_finder.py", "v2/guideline_verifier.py", "v2/gliner_training.py", "v2/glossary_clean.py",
           "v2/guideline_schema.py")
DATA_FILES = {"train/en-vi-train.csv": "en-vi-train.csv", "train/alignment_review.jsonl": "alignment_review.jsonl",
              "public test/en-vi-public_test.csv": "en-vi-public_test.csv",
              "private test/private_test_input.csv": "private_test_input.csv"}

KERNEL_TEMPLATE = r'''
import glob, gzip, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
VENV = WORK / ".venv_gliner_pb7"
OUT = WORK / "bilingual_labels"
START = time.time()
SOURCES = __SOURCES__
RUNNER = __RUNNER__
ARGS = __ARGS__


def log(msg):
    print(f"[{time.time() - START:7.0f}s] {msg}", flush=True)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"{name} not found under /kaggle/input"
    return hits[0]


# Kaggle's Debian python has no ensurepip: make the venv without pip and install into it with the system pip
# (`pip --python`), as T48 did.
if not VENV.exists():
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(VENV)], check=True)
py = str(VENV / "bin" / "python")
pip = [sys.executable, "-m", "pip", "--python", py, "install", "--quiet"]
subprocess.run(pip + ["--ignore-installed", "protobuf>=7.0,<8"], check=True, timeout=300)
subprocess.run(pip + ["gliner==0.2.30", "sentencepiece", "protobuf>=7.0,<8"], check=True, timeout=600)
log(subprocess.check_output([py, "-c", "import torch, gliner, transformers, sentence_transformers, numpy; "
                             "print(torch.__version__, torch.cuda.is_available(), gliner.__version__, "
                             "transformers.__version__, sentence_transformers.__version__)"], text=True).strip())
try:
    subprocess.run([py, "-c", "import numba; print('numba', numba.__version__)"], check=True)
except subprocess.CalledProcessError:
    log("numba missing: alignment falls back to pure Python (slower)")

model_dir = WORK / "m1"
with zipfile.ZipFile(find("gliner_v2_full_best.zip")) as zf:
    zf.extractall(model_dir)
model_dir = model_dir / "best_model"
assert (model_dir / "gliner_config.json").is_file(), "best_model missing in the zip"

src = WORK / "src"
for rel, code in SOURCES.items():
    dest = src / "legalner_zero" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(code, encoding="utf-8")
runner = WORK / "build_bilingual_labels.py"
runner.write_text(RUNNER, encoding="utf-8")

env = dict(os.environ, PYTHONPATH=str(src), TOKENIZERS_PARALLELISM="false", HF_HUB_DOWNLOAD_TIMEOUT="180")
cmd = [py, str(runner), "--train-csv", find("en-vi-train.csv"), "--review", find("alignment_review.jsonl"),
       "--public-csv", find("en-vi-public_test.csv"), "--private-csv", find("private_test_input.csv"),
       "--ner-model", str(model_dir), "--device", "cuda", "--out-dir", str(OUT), *ARGS]
log("running " + " ".join(cmd[2:]))
subprocess.run(cmd, check=True, env=env)
for path in sorted(OUT.glob("*.jsonl")):
    with path.open("rb") as fin, gzip.open(str(path) + ".gz", "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)
    path.unlink()
shutil.rmtree(model_dir.parent, ignore_errors=True)
shutil.rmtree(VENV, ignore_errors=True)
log("done: " + ", ".join(f"{p.name} {p.stat().st_size // 1024} KiB" for p in sorted(OUT.iterdir())))
'''


def build_kernel(runner_args: list[str]) -> str:
    # package __init__ files stay empty: the repo's v2/__init__.py imports modules the runner does not need
    sources = {rel: "" if rel.endswith("__init__.py") else
               (ROOT / "src" / "legalner_zero" / rel).read_text(encoding="utf-8") for rel in MODULES}
    runner = (ROOT / "scripts" / "v2" / "build_bilingual_labels.py").read_text(encoding="utf-8")
    return (KERNEL_TEMPLATE.replace("__SOURCES__", repr(sources)).replace("__RUNNER__", repr(runner))
            .replace("__ARGS__", repr(runner_args)))


def create_dataset(slug: str, data_dir: Path, kaggle_bin: str, dry_run: bool) -> None:
    with TemporaryDirectory(prefix="kaggle-vlsp-") as directory:
        folder = Path(directory)
        for rel, name in DATA_FILES.items():
            shutil.copyfile(data_dir / rel, folder / name)
        meta = {"title": slug.split("/", 1)[1].replace("-", " "), "id": slug,
                "licenses": [{"name": "other"}]}
        (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("dataset files:", {p.name: p.stat().st_size for p in folder.iterdir()})
        if not dry_run:  # private unless --public is given: it is not
            subprocess.run([kaggle_bin, "datasets", "create", "-p", str(folder), "-r", "skip"], check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", required=True, help="owner/slug of the kernel to push")
    parser.add_argument("--dataset", required=True, help="owner/slug of the private VLSP dataset")
    parser.add_argument("--model-kernel", default="pengunins/legalner-v2-m1-full",
                        help="kernel whose output holds gliner_v2_full_best.zip")
    parser.add_argument("--create-dataset", type=Path, metavar="DATA_DIR",
                        help="create the private dataset from this folder (train/, public test/, private test/)")
    parser.add_argument("--runner-args", nargs=argparse.REMAINDER, default=[],
                        help="extra arguments for build_bilingual_labels.py (e.g. --limit-docs 2)")
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.create_dataset:
        create_dataset(args.dataset, args.create_dataset, args.kaggle_bin, args.dry_run)
    code = build_kernel(args.runner_args)
    compile(code, "run_bilingual_labels.py", "exec")
    metadata = {
        "id": args.kernel, "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_bilingual_labels.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [args.dataset], "kernel_sources": [args.model_kernel], "competition_sources": [],
        "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-bilingual-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"kernel code {len(code)} chars; runner args {args.runner_args}")
        if args.dry_run:
            return
        subprocess.run([args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"],
                       check=True)


if __name__ == "__main__":
    main()
