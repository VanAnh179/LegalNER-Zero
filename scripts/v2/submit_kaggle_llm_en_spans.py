"""Push a Kaggle kernel that runs the LLM finder (Qwen2.5-7B-Instruct, 4-bit, greedy) on entity_bitext rows.

The rows are embedded in the kernel (gzip + base64), so no dataset is needed. The kernel writes
/kaggle/working/llm_en_spans.jsonl with the raw answer per row; parse it locally with parse_llm_answer.
Never print or log the Kaggle token.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from legalner_zero.v2.en_span_finder import LLM_SYSTEM, prompt_for_llm

KERNEL_TEMPLATE = r'''
import base64, gzip, json, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.45"], check=True)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROWS = json.loads(gzip.decompress(base64.b64decode("""__DATA__""")).decode("utf-8"))
MODEL = "__MODEL__"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    MODEL, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16),
)
model.eval()
started = time.time()
out = open("/kaggle/working/llm_en_spans.jsonl", "w", encoding="utf-8")
BATCH = __BATCH__
for i in range(0, len(ROWS), BATCH):
    chunk = ROWS[i:i + BATCH]
    texts = [tok.apply_chat_template([{"role": "system", "content": r["system"]},
                                      {"role": "user", "content": r["prompt"]}],
                                     tokenize=False, add_generation_prompt=True) for r in chunk]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
    for r, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
        out.write(json.dumps({"key": r["key"], "answer": tok.decode(g, skip_special_tokens=True)},
                             ensure_ascii=False) + "\n")
    out.flush()
    print(f"{min(i + BATCH, len(ROWS))}/{len(ROWS)} {time.time() - started:.0f}s", flush=True)
out.close()
print("done", len(ROWS), "rows", round(time.time() - started), "s")
'''


def build_kernel(rows: list[dict], model: str, batch: int) -> str:
    payload = [
        {"key": f"{r['segment_id']}#{r['entity_index']}", "system": LLM_SYSTEM,
         "prompt": prompt_for_llm(r["vi_sentence"], r["vi"], r["label"], r["en_text"])}
        for r in rows if r["en_text"].strip()
    ]
    data = base64.b64encode(gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))).decode("ascii")
    return (KERNEL_TEMPLATE.replace("__DATA__", data).replace("__MODEL__", model)
            .replace("__BATCH__", str(batch)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="entity_bitext.jsonl")
    parser.add_argument("--kernel", required=True, help="owner/slug")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    code = build_kernel(rows, args.model, args.batch)
    metadata = {
        "id": args.kernel, "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_llm_en_spans.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-llm-spans-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"kernel code {len(code)} chars, {sum(1 for r in rows if r['en_text'].strip())} rows")
        if args.dry_run:
            return
        subprocess.run([args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"],
                       check=True)


if __name__ == "__main__":
    main()
