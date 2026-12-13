"""Package and submit the v2 0-shot Qwen2.5-7B-Instruct Tri-View distillation job to Kaggle GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_script(
    sources: dict[str, str],
    runner_source: str,
    config_json: str,
    dataset_slug: str,
) -> str:
    dataset_folder = dataset_slug.split("/", 1)[1]
    return f'''import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "transformers>=4.46.0", "accelerate>=0.34.0", "bitsandbytes>=0.44.0"],
    check=True,
    timeout=600,
)

with TemporaryDirectory(prefix="legalner-v2-") as directory:
    root = Path(directory)
    pkg = root / "legalner_zero" / "v2"
    pkg.mkdir(parents=True)
    (root / "legalner_zero" / "__init__.py").write_text("", encoding="utf-8")
    for name, src in {sources!r}.items():
        if name == "structure.py":
            (root / "legalner_zero" / name).write_text(src, encoding="utf-8")
        else:
            (pkg / name).write_text(src, encoding="utf-8")

    cfg_path = root / "distill_qwen7b_0shot.json"
    cfg_path.write_text({config_json!r}, encoding="utf-8")
    runner_path = root / "run_view1_teacher_qwen7b.py"
    runner_path.write_text({runner_source!r}, encoding="utf-8")

    input_root = Path("/kaggle/input") / {dataset_folder!r}
    train_cands = input_root / "silver_train_candidates.jsonl"
    dev_cands = input_root / "silver_dev_candidates.jsonl"
    out_dir = Path("/kaggle/working/silver_distilled")

    env = dict(os.environ)
    env["PYTHONPATH"] = directory
    subprocess.run(
        [
            sys.executable,
            str(runner_path),
            "--train-candidates", str(train_cands),
            "--dev-candidates", str(dev_cands),
            "--config", str(cfg_path),
            "--out-dir", str(out_dir),
        ],
        check=True,
        env=env,
    )
'''


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, help="Kaggle username/kernel-slug")
    parser.add_argument("--candidates-dataset", required=True, help="Kaggle dataset containing silver_*_candidates.jsonl")
    parser.add_argument("--config", type=Path, default=Path("configs/v2/distill_qwen7b_0shot.json"))
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100"))
    parser.add_argument("--dry-run", action="store_true", help="Build kernel bundle locally without pushing to Kaggle")
    args = parser.parse_args(argv)

    for arg_name, val in (("--kernel", args.kernel), ("--candidates-dataset", args.candidates_dataset)):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", val):
            parser.error(f"{arg_name} must be username/slug")

    root = Path(__file__).resolve().parents[2]
    v2_names = (
        "__init__.py",
        "structure_v2.py",
        "selective_context.py",
        "guideline_schema.py",
        "guideline_verifier.py",
        "data_prep.py",
    )
    sources = {"structure.py": (root / "src/legalner_zero/structure.py").read_text(encoding="utf-8")}
    for name in v2_names:
        sources[name] = (root / "src/legalner_zero/v2" / name).read_text(encoding="utf-8")

    runner_source = (root / "scripts/v2/run_view1_teacher_qwen7b.py").read_text(encoding="utf-8")
    config_json = args.config.read_text(encoding="utf-8")
    code = build_kaggle_script(sources, runner_source, config_json, args.candidates_dataset)

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_v2_distill.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [args.candidates_dataset],
    }

    with TemporaryDirectory(prefix="kaggle-v2-distill-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            print(f"Dry-run OK: packaged {len(code)} chars for kernel {args.kernel}")
            return
        subprocess.run(
            ["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator, "--timeout", "3600"],
            check=True,
        )


if __name__ == "__main__":
    main()
