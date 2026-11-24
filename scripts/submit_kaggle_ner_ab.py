"""Run the paired NER experiment on private Kaggle compute."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from legalner_zero.run_ner_ab import input_arguments, prepare_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument("--kernel", required=True, help="Kaggle username/kernel-slug")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "cpu"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", args.kernel):
        parser.error("--kernel must be username/kernel-slug")

    root = Path(__file__).resolve().parents[1]
    names = ("__init__.py", "structure.py", "ner_context.py", "run_ner_ab.py")
    sources = {name: (root / "src/legalner_zero" / name).read_text(encoding="utf-8") for name in names}
    requirements = (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    runtime = [line for line in requirements if line.startswith(("transformers==", "huggingface-hub=="))]
    payload = json.dumps(prepare_inputs(args), ensure_ascii=False)
    gpu = args.accelerator != "cpu"
    device = "cuda" if gpu else "cpu"

    code = f'''import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *{runtime!r}], check=True, timeout=420)
with TemporaryDirectory(prefix="legalner-ab-") as directory:
    package = Path(directory) / "legalner_zero"
    package.mkdir()
    for name, source in {sources!r}.items():
        (package / name).write_text(source, encoding="utf-8")
    sys.path.insert(0, directory)
    from legalner_zero.run_ner_ab import run_experiment
    result = run_experiment(json.loads({payload!r}), Path("/kaggle/working/t06-ner-ab"), {device!r})
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
'''
    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_ner_ab.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
    }
    with TemporaryDirectory(prefix="kaggle-ner-ab-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        command = ["kaggle", "kernels", "push", "-p", str(folder), "--timeout", "1800"]
        if gpu:
            command.extend(["--accelerator", args.accelerator])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
