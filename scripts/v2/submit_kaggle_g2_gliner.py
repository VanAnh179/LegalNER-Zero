"""Package and submit the Gate 2 locked GLiNER inference (B1, M1-mono, M1-biling, M1-full + ablation) to Kaggle T4.

Inputs on Kaggle: the label-free eval inputs dataset (prepare_g2_eval_inputs.py) and the three T48 M1 kernels, whose
outputs hold gliner_v2_{mono,biling,full}_best.zip. The kernel checks each zip against locked_eval_g2.json, unpacks
best_model/, runs infer_locked_g2_gliner.py once, and leaves predictions, timing log and SHA256SUMS.txt in
/kaggle/working/g2_gliner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

M1_MODES = ("mono", "biling", "full")


def build_kaggle_script(sources: dict[str, str], scripts: dict[str, str], lock_json: str, code_ref: str) -> str:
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
OUT_DIR = WORK / "g2_gliner"
VENV_DIR = Path("/tmp/.venv_gliner_pb7")
START = time.monotonic()
CODE_REF = {code_ref!r}
LOCK = json.loads({lock_json!r})
STATUS = {{"state": "initializing", "code_ref": CODE_REF, "lock_version": LOCK["version"],
           "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat()}}


def log(msg):
    print(f"[{{time.monotonic() - START:.1f}}s] {{msg}}", flush=True)


def save_status():
    path = WORK / "kaggle_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def find_input_file(filename):
    hits = sorted(glob.glob(f"/kaggle/input/**/{{filename}}", recursive=True))
    assert len(hits) == 1, f"expected one {{filename}} under /kaggle/input, found {{hits}}"
    return Path(hits[0])


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_venv():
    # Same isolated venv as T48: mDeBERTa's slow-tokenizer conversion needs protobuf>=7.
    if not VENV_DIR.exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(VENV_DIR)],
                       check=True)
    venv_py = VENV_DIR / "bin" / "python"
    pip = [sys.executable, "-m", "pip", "--python", str(venv_py), "install", "--quiet"]
    subprocess.run(pip + ["--ignore-installed", "protobuf>=7.0,<8"], check=True, timeout=300)
    subprocess.run(pip + ["gliner==0.2.30", "sentencepiece", "protobuf>=7.0,<8"], check=True, timeout=600)
    return venv_py


def unpack_m1(mode, system):
    zip_path = find_input_file(f"gliner_v2_{{mode}}_best.zip")
    digest = sha256(zip_path)
    assert digest == system["checkpoint"]["zip_sha256"], f"{{zip_path}}: {{digest}} != locked zip"
    target = Path(f"/tmp/m1_{{mode}}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target, members=[n for n in zf.namelist() if n.startswith("best_model/")])
    return target / "best_model"


def main():
    save_status()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    log("Installing gliner==0.2.30 with protobuf>=7 in an isolated venv")
    venv_py = bootstrap_venv()
    inputs_dir = find_input_file("tier_a_dev40.jsonl").parent
    model_args = []
    for mode in {M1_MODES!r}:
        name = "M1-" + mode
        model_dir = unpack_m1(mode, LOCK["systems"][name])
        model_args += ["--model-dir", f"{{name}}={{model_dir}}"]
        log(f"{{name}}: zip hash matches the lock, unpacked to {{model_dir}}")
    STATUS["state"] = "inference"
    save_status()
    with TemporaryDirectory(prefix="legalner-g2-") as directory:
        root = Path(directory)
        for rel, src in {sources!r}.items():
            dest = root / "legalner_zero" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")
        for name, src in {scripts!r}.items():
            (root / name).write_text(src, encoding="utf-8")
        lock_path = root / "locked_eval_g2.json"
        lock_path.write_text({lock_json!r}, encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=directory, LEGALNER_CODE_REF=CODE_REF)
        subprocess.run(
            [str(venv_py), str(root / "infer_locked_g2_gliner.py"), "--lock", str(lock_path),
             "--inputs-dir", str(inputs_dir), "--out-dir", str(OUT_DIR), *model_args],
            check=True, env=env,
        )
    manifest = json.loads((OUT_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    STATUS["environment"] = manifest["environment"]
    STATUS["runs"] = len(manifest["runs"])
    STATUS["inference_seconds"] = manifest["total_seconds"]
    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    save_status()
    log(f"Completed: {{STATUS['runs']}} runs in {{STATUS['inference_seconds']}}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        STATUS["state"] = "failed"
        STATUS["error"] = repr(exc)
        save_status()
        raise
'''


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, help="Kaggle username/kernel-slug")
    parser.add_argument("--inputs-dataset", required=True, help="Kaggle dataset with the label-free eval inputs")
    parser.add_argument("--m1-kernel", action="append", required=True,
                        help="Kaggle kernel whose output holds a gliner_v2_<mode>_best.zip (give all three)")
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100"))
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-bundle", type=Path, help="With --dry-run, also copy the kernel folder here")
    args = parser.parse_args(argv)

    for value in [args.kernel, args.inputs_dataset, *args.m1_kernel]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", value):
            parser.error(f"{value} must be username/slug")
    if len(args.m1_kernel) != len(M1_MODES):
        parser.error("give --m1-kernel once for each of mono, biling, full")

    root = Path(__file__).resolve().parents[2]
    status = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                            cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    if status and not args.dry_run:
        raise SystemExit("Commit src/, scripts/ and configs/ first: the run must come from a recorded commit")
    code_ref = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()

    pkg = root / "src/legalner_zero"
    sources = {p.relative_to(pkg).as_posix(): p.read_text(encoding="utf-8") for p in sorted(pkg.rglob("*.py"))}
    scripts = {
        name: (root / "scripts/v2" / name).read_text(encoding="utf-8")
        for name in ("infer_locked_g2_gliner.py", "train_gliner_v2.py")
    }
    code = build_kaggle_script(sources, scripts, args.lock.read_text(encoding="utf-8"), code_ref)
    compile(code, "run_kaggle_g2_gliner.py", "exec")

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_g2_gliner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.inputs_dataset],
        "kernel_sources": list(args.m1_kernel),
        "competition_sources": [],
        "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-g2-gliner-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            if args.write_bundle:
                args.write_bundle.mkdir(parents=True, exist_ok=True)
                for fp in folder.iterdir():
                    (args.write_bundle / fp.name).write_bytes(fp.read_bytes())
            print(f"Dry-run OK: {len(code)} chars, code_ref {code_ref[:7]}, kernel {args.kernel}")
            return
        subprocess.run([args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator],
                       check=True)


if __name__ == "__main__":
    main()
