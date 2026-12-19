"""Score MT outputs with real COMET models on a private Kaggle GPU (T57 trial, T65 GĐ 3 scoring).

Input: one JSONL of items {"id", "src", "mt", "ref"?}. The kernel installs unbabel-comet and writes, per item,
  comet     Unbabel/wmt22-comet-da (reference-based; only items with ref)
  qe        reference-free quality: Unbabel/wmt22-cometkiwi-da when Hugging Face lets the kernel download it
            (the model is gated); otherwise the LaBSE cosine between source and output (qe_kind says which)
Outputs in /kaggle/working: comet_scores.jsonl, comet_status.json (versions, model ids, errors, timings).

  python scripts/v2/submit_kaggle_comet.py --kernel pengunins/legalner-v2-comet-t57 --items items.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

KERNEL_TEMPLATE = r'''
import base64, json, os, subprocess, sys, time, traceback, zlib
from pathlib import Path

WORK = Path("/kaggle/working")
START = time.monotonic()
STATUS = {"state": "starting", "ref_model": REF_MODEL, "qe_model": QE_MODEL, "errors": []}


def save():
    STATUS["seconds"] = round(time.monotonic() - START, 1)
    (WORK / "comet_status.json").write_text(json.dumps(STATUS, ensure_ascii=False, indent=2), encoding="utf-8")


items = json.loads(zlib.decompress(base64.b64decode(PAYLOAD)).decode("utf-8"))
STATUS["items"] = len(items)
save()
# unbabel-comet pins protobuf 4.x; transformers would then import Kaggle's TensorFlow (needs protobuf>=5) and fail
# (first T57 trial run). COMET is PyTorch only: keep TensorFlow out.
os.environ.update(USE_TF="0", TRANSFORMERS_NO_TF="1", USE_TORCH="1")
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "tensorflow", "tensorflow-cpu", "tf-keras"],
               check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unbabel-comet", "sentence-transformers"], check=True)
import torch
from comet import download_model, load_from_checkpoint
STATUS["torch"] = torch.__version__
STATUS["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
import comet as _c
STATUS["unbabel_comet"] = getattr(_c, "__version__", "?")
save()

scores = {it["id"]: {"id": it["id"]} for it in items}
with_ref = [it for it in items if it.get("ref")]
t0 = time.monotonic()
model = load_from_checkpoint(download_model(REF_MODEL))
out = model.predict([{"src": it["src"], "mt": it["mt"], "ref": it["ref"]} for it in with_ref],
                    batch_size=BATCH, gpus=1, progress_bar=False)
for it, s in zip(with_ref, out.scores):
    scores[it["id"]]["comet"] = float(s)
STATUS["comet_seconds"] = round(time.monotonic() - t0, 1)
STATUS["comet_items"] = len(with_ref)
del model
torch.cuda.empty_cache()
save()

t0 = time.monotonic()
qe_kind = None
try:
    qe = load_from_checkpoint(download_model(QE_MODEL))
    out = qe.predict([{"src": it["src"], "mt": it["mt"]} for it in items], batch_size=BATCH, gpus=1, progress_bar=False)
    for it, s in zip(items, out.scores):
        scores[it["id"]]["qe"] = float(s)
    qe_kind = QE_MODEL
except Exception as exc:  # gated model without a token, or download failure
    STATUS["errors"].append({"qe_model": QE_MODEL, "error": repr(exc)[:500]})
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    a = st.encode([it["src"] for it in items], batch_size=64, convert_to_tensor=True, normalize_embeddings=True)
    b = st.encode([it["mt"] for it in items], batch_size=64, convert_to_tensor=True, normalize_embeddings=True)
    for it, s in zip(items, (a * b).sum(dim=1).tolist()):
        scores[it["id"]]["qe"] = float(s)
    qe_kind = "sentence-transformers/LaBSE cosine (fallback)"
for v in scores.values():
    v["qe_kind"] = qe_kind
STATUS["qe_kind"] = qe_kind
STATUS["qe_seconds"] = round(time.monotonic() - t0, 1)
with (WORK / "comet_scores.jsonl").open("w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps(scores[it["id"]], ensure_ascii=False) + "\n")
STATUS["state"] = "completed"
save()
'''


def render(items: list[dict], ref_model: str, qe_model: str, batch: int) -> str:
    payload = base64.b64encode(zlib.compress(json.dumps(items, ensure_ascii=False).encode("utf-8"), 9)).decode("ascii")
    head = f"PAYLOAD = {payload!r}\nREF_MODEL = {ref_model!r}\nQE_MODEL = {qe_model!r}\nBATCH = {batch!r}\n"
    return head + KERNEL_TEMPLATE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--ref-model", default="Unbabel/wmt22-comet-da")
    parser.add_argument("--qe-model", default="Unbabel/wmt22-cometkiwi-da")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", args.kernel):
        parser.error("--kernel must be username/kernel-slug")
    items = [json.loads(line) for line in args.items.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids) or not all(it.get("src") and it.get("mt") is not None for it in items):
        parser.error("items need unique id, src and mt")
    code = render(items, args.ref_model, args.qe_model, args.batch)
    compile(code, "<comet_kernel>", "exec")
    meta = {"id": args.kernel, "title": args.kernel.split("/", 1)[1].replace("-", " "), "code_file": "run_comet.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "kernel_sources": [],
            "competition_sources": [], "model_sources": []}
    if args.dry_run:
        print(f"Dry-run OK: {len(items)} items, {sum(1 for it in items if it.get('ref'))} with ref, {len(code)} chars")
        return 0
    with TemporaryDirectory(prefix="kaggle-comet-") as d:
        (Path(d) / "run_comet.py").write_text(code, encoding="utf-8")
        (Path(d) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        subprocess.run(["kaggle", "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
