"""Submit T58 (4b) diagnostic to Kaggle T4: M2 (locked Qwen2.5-3B QLoRA Epoch 3) with English K=0 prompt on IntLawNER 605.

Separates QLoRA cross-lingual weight forgetting from Vietnamese prompt language mismatch (~15 min on T4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_m2_en_script(
    sources: dict[str, str],
    diag_source: str,
    lock_json: str,
    *,
    code_ref: str,
    batch_size: int = 8,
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

WORK = Path("/kaggle/working")
OUT_DIR = WORK / "t58_m2_en_intlawner"
START = time.monotonic()
CODE_REF = {code_ref!r}
LOCK = json.loads({lock_json!r})
STATUS = {{
    "state": "initializing",
    "task": "T58_4b_M2_EN_prompt_IntLawNER",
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
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def locate_file(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{{name}}", recursive=True))
    assert hits, f"Missing {{name}} under /kaggle/input"
    return Path(hits[0])


def locate_m2_adapter() -> Path:
    expected = LOCK["systems"]["M2"]["adapter"]["adapter_model_sha256"]
    for hit in sorted(glob.glob("/kaggle/input/**/best_adapter/adapter_model.safetensors", recursive=True)):
        p = Path(hit)
        if sha256(p) == expected:
            return p.parent
    raise FileNotFoundError(f"Could not find locked M2 best_adapter with sha256={{expected}}")


def main() -> None:
    save_status()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
            "transformers>=4.46.0,<5", "accelerate>=0.34.0", "bitsandbytes>=0.45.0", "peft>=0.13.0",
        ],
        check=True,
        timeout=600,
    )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    assert torch.cuda.is_available()
    in_path = locate_file("tier_c_intlawner_test.jsonl")
    assert sha256(in_path) == LOCK["eval_inputs"]["tier_c"]["intlawner_test"]["sha256"]
    adapter_dir = locate_m2_adapter()
    log(f"Verified IntLawNER input={{in_path}} and M2 adapter={{adapter_dir}}")

    with TemporaryDirectory(prefix="legalner-t58-m2en-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        (pkg_root / "v2").mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")
        (root / "run_t58_diagnostics.py").write_text({diag_source!r}, encoding="utf-8")

        sys.path.insert(0, directory)
        from legalner_zero.v2.gollie_training import decode_and_project_gollie_output
        from legalner_zero.v2.locked_eval import read_jsonl, write_jsonl, write_sha256sums
        from legalner_zero.v2.score_extended import check_file
        from run_t58_diagnostics import build_gollie_zero_shot_messages_en

        rows = read_jsonl(in_path)
        base_model = LOCK["systems"]["M2"]["base_model"]
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_config, device_map={{"": 0}},
            torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.do_sample = False
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(model.generation_config, attr):
                    setattr(model.generation_config, attr, None)

        prompts = {{
            r["segment_id"]: tokenizer.apply_chat_template(
                build_gollie_zero_shot_messages_en(r["text"]),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in rows
        }}
        ordered = sorted(rows, key=lambda r: (len(prompts[r["segment_id"]]), r["segment_id"]))
        raw_out = {{}}
        t0 = time.monotonic()
        bs = {int(batch_size)}
        oom_fb = 0

        def _gen(chunk):
            nonlocal oom_fb
            try:
                inp = tokenizer([prompts[r["segment_id"]] for r in chunk], return_tensors="pt", padding=True).to(model.device)
                plen = inp["input_ids"].shape[1]
                with torch.no_grad():
                    out = model.generate(**inp, do_sample=False, max_new_tokens=512, pad_token_id=tokenizer.pad_token_id)
                return {{r["segment_id"]: tokenizer.decode(seq[plen:], skip_special_tokens=True) for r, seq in zip(chunk, out, strict=True)}}
            except torch.cuda.OutOfMemoryError:
                oom_fb += 1
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                mid = max(1, len(chunk) // 2)
                return {{**_gen(chunk[:mid]), **_gen(chunk[mid:])}}

        for i in range(0, len(ordered), bs):
            raw_out.update(_gen(ordered[i : i + bs]))
            done = len(raw_out)
            if done % 80 < bs or done == len(ordered):
                log(f"[M2-EN IntLawNER] {{done}}/{{len(ordered)}} elapsed={{time.monotonic() - t0:.1f}}s oom_fb={{oom_fb}}")

        infer_s = round(time.monotonic() - t0, 3)
        raw_rows, v3_rows = [], []
        for r in rows:
            sid = r["segment_id"]
            ro = raw_out[sid]
            raw_rows.append({{"segment_id": sid, "text": r["text"], "entities": decode_and_project_gollie_output(ro, r["text"], apply_view3=False), "raw_output": ro}})
            v3_rows.append({{"segment_id": sid, "text": r["text"], "entities": decode_and_project_gollie_output(ro, r["text"], apply_view3=True), "raw_output": ro}})

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        p_raw = OUT_DIR / "M2_EN_prompt__intlawner__raw.jsonl"
        p_v3 = OUT_DIR / "M2_EN_prompt__intlawner__view3.jsonl"
        write_jsonl(p_raw, raw_rows)
        write_jsonl(p_v3, v3_rows)
        assert not check_file(p_raw)["problems"]
        assert not check_file(p_v3)["problems"]

        summary = {{
            "task": "T58_4b_M2_EN_prompt_IntLawNER",
            "diagnostic_only": True,
            "not_part_of_locked_g2_v1": True,
            "base_model": base_model,
            "adapter_model_sha256": LOCK["systems"]["M2"]["adapter"]["adapter_model_sha256"],
            "rows": len(rows),
            "entities_raw": sum(len(r["entities"]) for r in raw_rows),
            "entities_raw_van_ban": sum(1 for r in raw_rows for e in r["entities"] if e["label"] == "VAN_BAN"),
            "entities_view3": sum(len(r["entities"]) for r in v3_rows),
            "entities_view3_van_ban": sum(1 for r in v3_rows for e in r["entities"] if e["label"] == "VAN_BAN"),
            "infer_seconds": infer_s,
            "ms_per_row": round(1000.0 * infer_s / len(rows), 1),
            "oom_fallbacks": oom_fb,
        }}
        (OUT_DIR / "t58_m2_en_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
        write_sha256sums(OUT_DIR)
        STATUS["state"] = "completed"
        STATUS["summary"] = summary
        STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
        save_status()
        log("Completed: " + json.dumps(summary))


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
    parser.add_argument("--m2-adapter-kernel", required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--batch-size", type=int, default=8)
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
        "v2/gollie_training.py",
        "v2/locked_eval.py",
    )
    sources = {rel: (root / "src/legalner_zero" / rel).read_text(encoding="utf-8") for rel in rel_files}
    diag_source = (root / "scripts/v2/run_t58_diagnostics.py").read_text(encoding="utf-8")
    lock_json = args.lock.read_text(encoding="utf-8")
    code = build_kaggle_m2_en_script(sources, diag_source, lock_json, code_ref=code_ref, batch_size=args.batch_size)
    compile(code, "<kaggle_t58_m2_en>", "exec")

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_t58_m2_en_intlawner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.eval_inputs_dataset],
        "kernel_sources": [args.m2_adapter_kernel],
        "competition_sources": [],
        "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-t58-m2en-") as directory:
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
