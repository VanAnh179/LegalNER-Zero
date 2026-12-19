"""Submit T58 (4b) controlled 2x2 factorial diagnostic on IntLawNER 605 (Kaggle Tesla T4).

Strictly isolates QLoRA weight forgetting vs prompt language (holding GoLLIE Python schema,
XML tags, label scope, decoding params, and 4-bit NF4 base weights 100% constant):
  Cell 1: base3b_vi          (Qwen2.5-3B-Instruct base, NO adapter + original VI GoLLIE prompt)
  Cell 2: base3b_en_literal  (Qwen2.5-3B-Instruct base, NO adapter + 1-to-1 literal EN GoLLIE prompt)
  Cell 3: m2_qlora_vi        (M2 locked QLoRA Epoch 3 adapter      + original VI GoLLIE prompt)
  Cell 4: m2_qlora_en_literal(M2 locked QLoRA Epoch 3 adapter      + 1-to-1 literal EN GoLLIE prompt)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_m2_factorial_script(
    sources: dict[str, str],
    lock_json: str,
    *,
    code_ref: str,
    batch_size: int = 12,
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
OUT_DIR = WORK / "t58_factorial_intlawner"
START = time.monotonic()
CODE_REF = {code_ref!r}
LOCK = json.loads({lock_json!r})
STATUS = {{
    "state": "initializing",
    "task": "T58_4b_2x2_controlled_factorial_IntLawNER",
    "code_ref": CODE_REF,
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "cells": {{}},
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
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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
    _init = torch.empty(1, device="cuda:0")
    del _init
    torch.cuda.synchronize()

    in_path = locate_file("tier_c_intlawner_test.jsonl")
    assert sha256(in_path) == LOCK["eval_inputs"]["tier_c"]["intlawner_test"]["sha256"]
    adapter_dir = locate_m2_adapter()
    log(f"Verified IntLawNER input={{in_path}} and locked M2 adapter={{adapter_dir}}")

    with TemporaryDirectory(prefix="legalner-t58-fact-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        (pkg_root / "v2").mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")

        sys.path.insert(0, directory)
        from legalner_zero.v2.gollie_training import decode_and_project_gollie_output
        from legalner_zero.v2.guideline_schema import build_gollie_zero_shot_messages
        from legalner_zero.v2.locked_eval import read_jsonl, write_jsonl, write_sha256sums
        from legalner_zero.v2.score_extended import check_file

        rows = read_jsonl(in_path)
        base_model_name = LOCK["systems"]["M2"]["base_model"]
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, quantization_config=bnb_config, device_map={{"": 0}},
            torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=True,
        )
        base_model.eval()
        if getattr(base_model, "generation_config", None) is not None:
            base_model.generation_config.do_sample = False
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(base_model.generation_config, attr):
                    setattr(base_model.generation_config, attr, None)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        bs = {int(batch_size)}

        def run_cell(cell_name: str, model, prompt_lang: str) -> dict:
            STATUS["state"] = f"running_{{cell_name}}"
            save_status()
            prompts = {{
                r["segment_id"]: tokenizer.apply_chat_template(
                    build_gollie_zero_shot_messages(r["text"], prompt_lang=prompt_lang),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in rows
            }}
            ordered = sorted(rows, key=lambda r: (len(prompts[r["segment_id"]]), r["segment_id"]))
            raw_out = {{}}
            t0 = time.monotonic()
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
                if done % 120 < bs or done == len(ordered):
                    log(f"[{{cell_name}}] {{done}}/{{len(ordered)}} elapsed={{time.monotonic() - t0:.1f}}s oom_fb={{oom_fb}}")

            infer_s = round(time.monotonic() - t0, 3)
            raw_rows, v3_rows = [], []
            for r in rows:
                sid = r["segment_id"]
                ro = raw_out[sid]
                raw_rows.append({{"segment_id": sid, "text": r["text"], "entities": decode_and_project_gollie_output(ro, r["text"], apply_view3=False), "raw_output": ro}})
                v3_rows.append({{"segment_id": sid, "text": r["text"], "entities": decode_and_project_gollie_output(ro, r["text"], apply_view3=True), "raw_output": ro}})

            p_raw = OUT_DIR / f"{{cell_name}}__intlawner__raw.jsonl"
            p_v3 = OUT_DIR / f"{{cell_name}}__intlawner__view3.jsonl"
            write_jsonl(p_raw, raw_rows)
            write_jsonl(p_v3, v3_rows)
            assert not check_file(p_raw)["problems"]
            assert not check_file(p_v3)["problems"]

            cell_info = {{
                "cell": cell_name,
                "prompt_lang": prompt_lang,
                "rows": len(rows),
                "entities_raw": sum(len(r["entities"]) for r in raw_rows),
                "entities_raw_van_ban": sum(1 for r in raw_rows for e in r["entities"] if e["label"] == "VAN_BAN"),
                "entities_view3": sum(len(r["entities"]) for r in v3_rows),
                "entities_view3_van_ban": sum(1 for r in v3_rows for e in r["entities"] if e["label"] == "VAN_BAN"),
                "infer_seconds": infer_s,
                "ms_per_row": round(1000.0 * infer_s / len(rows), 1),
                "oom_fallbacks": oom_fb,
            }}
            STATUS["cells"][cell_name] = cell_info
            save_status()
            log(f"Finished {{cell_name}}: " + json.dumps(cell_info))
            return cell_info

        # Phase A: Base Qwen2.5-3B-Instruct (NO QLoRA adapter)
        run_cell("base3b_vi", base_model, "vi")
        run_cell("base3b_en_literal", base_model, "en_literal")

        # Phase B: Attach locked M2 QLoRA Epoch 3 adapter onto exact same 4-bit base model
        m2_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        m2_model.eval()
        if getattr(m2_model, "generation_config", None) is not None:
            m2_model.generation_config.do_sample = False
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(m2_model.generation_config, attr):
                    setattr(m2_model.generation_config, attr, None)

        run_cell("m2_qlora_vi", m2_model, "vi")
        run_cell("m2_qlora_en_literal", m2_model, "en_literal")

        summary = {{
            "task": "T58_4b_2x2_controlled_factorial_IntLawNER",
            "diagnostic_only": True,
            "not_part_of_locked_g2_v1": True,
            "base_model": base_model_name,
            "adapter_model_sha256": LOCK["systems"]["M2"]["adapter"]["adapter_model_sha256"],
            "design": "2x2 factorial: (Base-3B vs M2-QLoRA) x (VI GoLLIE vs strict 1-to-1 EN-literal GoLLIE)",
            "cells": STATUS["cells"],
        }}
        (OUT_DIR / "t58_factorial_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
        write_sha256sums(OUT_DIR)
        STATUS["state"] = "completed"
        STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
        save_status()
        log("Completed 2x2 factorial in " + str(STATUS["total_wall_seconds"]) + "s")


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
    parser.add_argument("--batch-size", type=int, default=12)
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
    lock_json = args.lock.read_text(encoding="utf-8")
    code = build_kaggle_m2_factorial_script(sources, lock_json, code_ref=code_ref, batch_size=args.batch_size)
    compile(code, "<kaggle_t58_factorial>", "exec")

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_t58_factorial_intlawner.py",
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
    with TemporaryDirectory(prefix="kaggle-t58-fact-") as directory:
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
