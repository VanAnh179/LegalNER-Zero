"""T65: push the Gate 3 GPU scoring kernel (COMET, COMET-QE or LaBSE fallback, EPR name locator) to Kaggle T4.

Input: gd3_gpu_plan.json from `score_gd3_official.py plan` (embedded in the kernel, zlib + base64).
Inputs on Kaggle: the locked M1-full checkpoint (kernel output pengunins/legalner-v2-m1-full, zip hash checked);
LaBSE, wmt22-comet-da and (if Hugging Face allows) wmt22-cometkiwi-da from the hub (internet on).
Steps: 1. name locator (GLiNER 0.2.30 in an isolated venv with protobuf>=7, as T48/T50), one finder per suite with
that suite's contrast list; 2. unbabel-comet in its own clean venv (pinned stack as fallback): reference COMET on
items with ref, QE on items flagged qe.
Outputs in /kaggle/working: locate_results.jsonl, comet_scores.jsonl, gd3_gpu_status.json.
Never print or log the Kaggle token.

  python scripts/v2/submit_kaggle_gd3_gpu.py --kernel pengunins/legalner-v2-gd3-gpu \
      --plan outputs/v2/t65_gd3_official/gd3_gpu_plan.json
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import zlib

ROOT = Path(__file__).resolve().parents[2]
MODULES = ("__init__.py", "score.py", "v2/__init__.py", "v2/bilingual_labels.py", "v2/bitext_align.py",
           "v2/en_span_finder.py", "v2/guideline_verifier.py", "v2/gliner_training.py", "v2/glossary_clean.py",
           "v2/guideline_schema.py", "v2/eamt_eval.py")
SCRIPTS = ("find_en_spans.py", "eval_eamt.py")

LOCATE_RUNNER = r'''
import json, sys, time
from pathlib import Path
from eval_eamt import ner_locator

plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
model_dir, out = sys.argv[2], Path(sys.argv[3])
with out.open("w", encoding="utf-8") as fh:
    for suite, spec in plan["locate"].items():
        t0 = time.time()
        locate = ner_locator(model_dir, threshold=plan["ner_threshold"], labse=plan["labse"], device="cuda",
                             contrast=[tuple(p) for p in spec["contrast"]])
        asks = spec["asks"]
        results = locate([(vi, label, hyp) for _, vi, label, hyp in asks]) if asks else []
        assert len(results) == len(asks)
        for (ask_id, *_), res in zip(asks, results):
            fh.write(json.dumps({"id": ask_id, "suite": suite, **res}, ensure_ascii=False) + "\n")
        print(f"{suite}: {len(asks)} asks in {time.time() - t0:.0f}s", flush=True)
'''

COMET_RUNNER = r'''
import json, sys, time, traceback
from pathlib import Path
plan_file, ref_model, qe_model, batch, out_file, status_file, gpus = sys.argv[1:8]
batch, gpus = int(batch), int(gpus)
status = {"errors": []}
import transformers.modeling_utils  # surfaces the real error if transformers cannot load its PyTorch side
import torch
from comet import download_model, load_from_checkpoint
import comet as _c
status["torch"] = torch.__version__
status["gpu"] = torch.cuda.get_device_name(0) if gpus and torch.cuda.is_available() else None
status["device"] = "cuda" if gpus else "cpu"
status["unbabel_comet"] = getattr(_c, "__version__", "?")
items = json.loads(Path(plan_file).read_text(encoding="utf-8"))["comet"]
scores = {it["id"]: {"id": it["id"]} for it in items}
with_ref = [it for it in items if it.get("ref")]
t0 = time.monotonic()
model = load_from_checkpoint(download_model(ref_model))
out = model.predict([{"src": it["src"], "mt": it["mt"], "ref": it["ref"]} for it in with_ref],
                    batch_size=batch, gpus=gpus, progress_bar=False)
for it, s in zip(with_ref, out.scores):
    scores[it["id"]]["comet"] = float(s)
status["comet_seconds"] = round(time.monotonic() - t0, 1)
status["comet_ref_items"] = len(with_ref)
del model
torch.cuda.empty_cache()
qe_items = [it for it in items if it.get("qe")]
t0 = time.monotonic()
qe_kind = None
if qe_items:
    try:
        qe = load_from_checkpoint(download_model(qe_model))
        out = qe.predict([{"src": it["src"], "mt": it["mt"]} for it in qe_items], batch_size=batch, gpus=gpus,
                         progress_bar=False)
        for it, s in zip(qe_items, out.scores):
            scores[it["id"]]["qe"] = float(s)
        qe_kind = qe_model
    except Exception as exc:  # gated model without a token, or download failure
        status["errors"].append({"qe_model": qe_model, "error": repr(exc)[:500]})
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("sentence-transformers/LaBSE", device="cuda" if gpus else "cpu")
        a = st.encode([it["src"] for it in qe_items], batch_size=64, convert_to_tensor=True, normalize_embeddings=True)
        b = st.encode([it["mt"] for it in qe_items], batch_size=64, convert_to_tensor=True, normalize_embeddings=True)
        for it, s in zip(qe_items, (a * b).sum(dim=1).tolist()):
            scores[it["id"]]["qe"] = float(s)
        qe_kind = "sentence-transformers/LaBSE cosine (fallback)"
status["qe_kind"] = qe_kind
status["qe_items"] = len(qe_items)
status["qe_seconds"] = round(time.monotonic() - t0, 1)
with open(out_file, "w", encoding="utf-8") as fh:
    for it in items:
        fh.write(json.dumps(scores[it["id"]], ensure_ascii=False) + "\n")
Path(status_file).write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
'''

KERNEL_TEMPLATE = r'''
import base64, glob, hashlib, json, os, shutil, subprocess, sys, time, zipfile, zlib
from pathlib import Path

WORK = Path("/kaggle/working")
VENV = WORK / ".venv_gliner_pb7"
START = time.monotonic()
PLAN = json.loads(zlib.decompress(base64.b64decode(__PAYLOAD__)).decode("utf-8"))
SOURCES = __SOURCES__
SCRIPTS = __SCRIPTS__
LOCATE_RUNNER = __RUNNER__
COMET_RUNNER = __COMET_RUNNER__
REF_MODEL, QE_MODEL, BATCH = __REF__, __QE__, __BATCH__
COMET_ONLY, GPUS = __COMET_ONLY__, __GPUS__
STATUS = {"state": "starting", "ref_model": REF_MODEL, "qe_model": QE_MODEL, "errors": [],
          "comet_items": len(PLAN["comet"]), "locate_asks": {k: len(v["asks"]) for k, v in PLAN["locate"].items()}}


def save():
    STATUS["seconds"] = round(time.monotonic() - START, 1)
    (WORK / "gd3_gpu_status.json").write_text(json.dumps(STATUS, ensure_ascii=False, indent=2), encoding="utf-8")


def log(msg):
    print(f"[{time.monotonic() - START:7.0f}s] {msg}", flush=True)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"{name} not found under /kaggle/input"
    return hits[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


save()
# ---- 1. name locator (isolated venv, as T48/T50)
plan_file = WORK / "plan.json"
plan_file.write_text(json.dumps(PLAN, ensure_ascii=False), encoding="utf-8")
src = WORK / "src"
for rel, code in SOURCES.items():
    dest = src / "legalner_zero" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(code, encoding="utf-8")
for name, code in SCRIPTS.items():
    (WORK / name).write_text(code, encoding="utf-8")
(WORK / "locate_runner.py").write_text(LOCATE_RUNNER, encoding="utf-8")
if COMET_ONLY:  # locator output already exists from an earlier run of the same plan
    STATUS["locate"] = "skipped (comet only)"
else:
    zip_path = find("gliner_v2_full_best.zip")
    STATUS["m1_zip_sha256_ok"] = sha256(zip_path) == PLAN["m1_zip_sha256"]
    assert STATUS["m1_zip_sha256_ok"], "M1-full zip does not match the lock"
    model_dir = WORK / "m1"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(model_dir, members=[n for n in zf.namelist() if n.startswith("best_model/")])
    model_dir = model_dir / "best_model"
    if not VENV.exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(VENV)], check=True)
    py = str(VENV / "bin" / "python")
    pip = [sys.executable, "-m", "pip", "--python", py, "install", "--quiet"]
    subprocess.run(pip + ["--ignore-installed", "protobuf>=7.0,<8"], check=True, timeout=300)
    subprocess.run(pip + ["gliner==0.2.30", "sentencepiece", "protobuf>=7.0,<8"], check=True, timeout=600)
    STATUS["locate_env"] = subprocess.check_output(
        [py, "-c", "import torch, gliner, transformers, sentence_transformers; print(torch.__version__, gliner.__version__,"
         " transformers.__version__, sentence_transformers.__version__)"], text=True).strip()
    save()
    t0 = time.monotonic()
    env = dict(os.environ, PYTHONPATH=f"{src}:{WORK}", TOKENIZERS_PARALLELISM="false", HF_HUB_DOWNLOAD_TIMEOUT="180")
    subprocess.run([py, str(WORK / "locate_runner.py"), str(plan_file), str(model_dir), str(WORK / "locate_results.jsonl")],
                   check=True, env=env, cwd=str(WORK))
    STATUS["locate_seconds"] = round(time.monotonic() - t0, 1)
    shutil.rmtree(model_dir.parent, ignore_errors=True)
    shutil.rmtree(VENV, ignore_errors=True)
save()

# ---- 2. COMET (reference) and QE, in an isolated venv
# v1/v2 of this kernel failed when unbabel-comet was installed over Kaggle's own stack (TensorFlow/protobuf, then
# transformers' lazy PreTrainedModel import). A clean venv lets pip resolve one consistent stack; the pinned stack is
# the fallback. Each attempt runs in its own process, so a failed import cannot end the kernel.
(WORK / "comet_runner.py").write_text(COMET_RUNNER, encoding="utf-8")
# torchmetrics 0.10 (pinned by unbabel-comet) imports pkg_resources: a clean venv needs setuptools<81
STACKS = [("latest", ["unbabel-comet==2.2.7", "sentence-transformers", "setuptools<81"]),
          ("pinned", ["unbabel-comet==2.2.7", "torch==2.6.0", "transformers==4.48.3", "huggingface-hub==0.27.1",
                      "numpy<2", "sentence-transformers==3.4.1", "setuptools<81"])]
cenv = dict(os.environ, USE_TF="0", TRANSFORMERS_NO_TF="1", USE_TORCH="1", TOKENIZERS_PARALLELISM="false",
            HF_HUB_DOWNLOAD_TIMEOUT="180")
STATUS["comet_attempts"] = []
for name, pkgs in STACKS:
    venv = WORK / f".venv_comet_{name}"
    attempt = {"stack": name, "packages": pkgs}
    STATUS["comet_attempts"].append(attempt)
    try:
        # Kaggle's python has no ensurepip: build the venv without pip and drive it with the system pip (as step 1)
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        cpy = str(venv / "bin" / "python")
        vpip = [sys.executable, "-m", "pip", "--python", cpy]
        subprocess.run(vpip + ["install", "-q"] + pkgs, check=True, timeout=1500)
        freeze = subprocess.check_output(vpip + ["list", "--format=freeze"], text=True, env=cenv)
        attempt["env"] = [l for l in freeze.splitlines() if l.split("==")[0].lower() in (
            "unbabel-comet", "torch", "transformers", "numpy", "protobuf", "pytorch-lightning", "torchmetrics",
            "sentence-transformers", "huggingface-hub")]
        save()
        proc = subprocess.run([cpy, str(WORK / "comet_runner.py"), str(plan_file), REF_MODEL, QE_MODEL, str(BATCH),
                               str(WORK / "comet_scores.jsonl"), str(WORK / "comet_status.json"), str(GPUS)],
                              env=cenv, cwd=str(WORK), capture_output=True, text=True)
        print(proc.stdout[-4000:], proc.stderr[-6000:], sep="\n", flush=True)
        attempt["returncode"] = proc.returncode
        if proc.returncode == 0:
            STATUS.update(json.loads((WORK / "comet_status.json").read_text(encoding="utf-8")))
            STATUS["comet_stack"] = name
            break
        attempt["stderr_tail"] = proc.stderr[-1500:]
    except Exception as exc:
        attempt["error"] = repr(exc)[:800]
    finally:
        shutil.rmtree(venv, ignore_errors=True)
        save()
if not (WORK / "comet_scores.jsonl").exists() or STATUS.get("comet_stack") is None:
    STATUS["state"] = "comet_failed"
    save()
    raise SystemExit("COMET failed in every stack; see comet_attempts in gd3_gpu_status.json")
plan_file.unlink()
STATUS["state"] = "completed"
save()
log("done")
'''


def build(plan: dict, ref_model: str, qe_model: str, batch: int, comet_only: bool = False, cpu: bool = False) -> str:
    sources = {rel: "" if rel.endswith("__init__.py") else
               (ROOT / "src" / "legalner_zero" / rel).read_text(encoding="utf-8") for rel in MODULES}
    scripts = {name: (ROOT / "scripts" / "v2" / name).read_text(encoding="utf-8") for name in SCRIPTS}
    payload = base64.b64encode(zlib.compress(json.dumps(plan, ensure_ascii=False).encode("utf-8"), 9)).decode("ascii")
    return (KERNEL_TEMPLATE.replace("__PAYLOAD__", repr(payload)).replace("__SOURCES__", repr(sources))
            .replace("__SCRIPTS__", repr(scripts)).replace("__RUNNER__", repr(LOCATE_RUNNER))
            .replace("__COMET_RUNNER__", repr(COMET_RUNNER))
            .replace("__REF__", repr(ref_model)).replace("__QE__", repr(qe_model)).replace("__BATCH__", repr(batch))
            .replace("__COMET_ONLY__", repr(comet_only)).replace("__GPUS__", repr(0 if cpu else 1)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model-kernel", default="pengunins/legalner-v2-m1-full")
    parser.add_argument("--ref-model", default="Unbabel/wmt22-comet-da")
    parser.add_argument("--qe-model", default="Unbabel/wmt22-cometkiwi-da")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--extra-items", type=Path, action="append", default=[],
                        help="extra COMET items {id, src, mt, ref?} scored with both models")
    parser.add_argument("--comet-only", action="store_true", help="skip the name locator (its output already exists)")
    parser.add_argument("--cpu", action="store_true", help="CPU kernel, no GPU queue (COMET only)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", args.kernel):
        parser.error("--kernel must be username/kernel-slug")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    for path in args.extra_items:  # e.g. the T57 COMET trial items: ids are prefixed with the file stem
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                plan["comet"].append({**item, "id": f"{path.stem}:{item['id']}", "qe": True})
    if args.cpu and not args.comet_only:
        parser.error("--cpu runs COMET only; add --comet-only")
    code = build(plan, args.ref_model, args.qe_model, args.batch, args.comet_only, args.cpu)
    compile(code, "run_gd3_gpu.py", "exec")
    meta = {"id": args.kernel, "title": args.kernel.split("/", 1)[1].replace("-", " "), "code_file": "run_gd3_gpu.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": not args.cpu,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
            "kernel_sources": [args.model_kernel], "competition_sources": [], "model_sources": []}
    asks = sum(len(v["asks"]) for v in plan["locate"].values())
    print(f"kernel code {len(code) // 1024} KiB; {len(plan['comet'])} COMET items, {asks} locator asks")
    if args.dry_run:
        return 0
    with TemporaryDirectory(prefix="kaggle-gd3-") as d:
        (Path(d) / meta["code_file"]).write_text(code, encoding="utf-8")
        (Path(d) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        subprocess.run(["kaggle", "kernels", "push", "-p", d] + ([] if args.cpu else ["--accelerator", "NvidiaTeslaT4"]),
                       check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
