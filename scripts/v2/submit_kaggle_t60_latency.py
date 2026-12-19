"""Submit T60 standardized 3-run GPU latency benchmark on a SINGLE Tesla T4 (CUDA_VISIBLE_DEVICES=0) on test120.

Measures warm-up + 3 full passes (mean +/- std ms/segment + peak VRAM) for:
  1. v1_otter_B (whoisjones/otter-cross-mmbert rev 8729188e, mode B context)
  2. B1 (urchade/gliner_multi-v2.1 rev 443d26d6, no_context)
  3. M1-full (locked T48 checkpoint aa3625ee, no_context)
  4. M1-case-aug (optional, included if T59 kernel output is attached)
  5. M2 (Qwen/Qwen2.5-3B-Instruct 4-bit + locked T49 best_adapter, heading_only, batch_size=8)
  6. B2 (Qwen/Qwen2.5-14B-Instruct 4-bit 0-shot, heading_only, batch_size=8 with OOM fallback)
  7. M3-surgical (M1-full on all 120 + M2 strictly on cued sentences, 3 timed runs)
Outputs ner_latency_3runs.json for Pareto F1-Latency plotting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def build_kaggle_t60_script(
    sources: dict[str, str],
    train_gliner_source: str,
    diag_source: str,
    lock_json: str,
    ner_ab_json: str,
    *,
    code_ref: str,
    include_case_aug: bool = False,
    m3_e2e_only: bool = False,
) -> str:
    return f'''import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

WORK = Path("/kaggle/working")
OUT_DIR = WORK / "t60_latency"
VENV_DIR = Path("/tmp/.venv_gliner_pb7")
START = time.monotonic()
CODE_REF = {code_ref!r}
LOCK = json.loads({lock_json!r})
NER_AB = json.loads({ner_ab_json!r})
INCLUDE_CASE_AUG = {bool(include_case_aug)}
M3_E2E_ONLY = {bool(m3_e2e_only)}
STATUS = {{
    "state": "initializing",
    "task": "T60_standardized_3run_latency_T4",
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


def find_input(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{{name}}", recursive=True))
    assert hits, f"Missing {{name}} under /kaggle/input"
    return Path(hits[0])


def unpack_zip(zip_name: str, target_dir: Path) -> Path:
    zp = find_input(zip_name)
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(target_dir, members=[n for n in zf.namelist() if n.startswith("best_model/")])
    return target_dir / "best_model"


def bootstrap_gliner_venv() -> Path:
    if not VENV_DIR.exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(VENV_DIR)], check=True)
    venv_py = VENV_DIR / "bin" / "python"
    pip = [sys.executable, "-m", "pip", "--python", str(venv_py), "install", "--quiet"]
    subprocess.run(pip + ["--ignore-installed", "protobuf>=7.0,<8"], check=True, timeout=300)
    subprocess.run(pip + ["gliner==0.2.30", "sentencepiece", "protobuf>=7.0,<8"], check=True, timeout=600)
    return venv_py


OTTER_BENCH = r"""
import json, statistics, sys
from pathlib import Path
from time import perf_counter
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel

sys.path.insert(0, sys.argv[1])
from legalner_zero.v2.locked_eval import read_jsonl
from legalner_zero.v2.selective_context import build_context_input

assert torch.cuda.is_available(), "CUDA GPU required on CUDA_VISIBLE_DEVICES=0"
_init = torch.empty(1, device="cuda:0")
del _init
torch.cuda.synchronize()

test_path = Path(sys.argv[2])
out_path = Path(sys.argv[3])
ner_ab = json.loads(sys.argv[4])
rows = read_jsonl(test_path)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(0)
t_load = perf_counter()
snap = snapshot_download(ner_ab["checkpoint"], revision=ner_ab["revision"], allow_patterns=["*.json", "*.py", "*.safetensors"])
otter = AutoModel.from_pretrained(snap, trust_remote_code=True).to("cuda:0").eval()
load_s = round(perf_counter() - t_load, 3)
otter_labels = list(ner_ab["labels"])
otter_inputs = [
    build_context_input(
        r["text"],
        r.get("heading") or "",
        r.get("before") or "",
        r.get("after") or "",
        mode="full_b",
    )[0]
    for r in rows
]
otter.predict(otter_inputs[:8], labels=otter_labels, threshold=float(ner_ab["threshold"]), batch_size=4)
torch.cuda.synchronize()
runs_s = []
for _ in range(3):
    torch.cuda.synchronize()
    t0 = perf_counter()
    otter.predict(otter_inputs, labels=otter_labels, threshold=float(ner_ab["threshold"]), batch_size=4)
    torch.cuda.synchronize()
    runs_s.append(round(perf_counter() - t0, 4))
ms_runs = [round(1000.0 * s / len(rows), 2) for s in runs_s]
rec = {{
    "rows": len(rows),
    "gpu_name": torch.cuda.get_device_name(0),
    "gpus_used": 1,
    "load_seconds": load_s,
    "runs_seconds": runs_s,
    "runs_ms_per_row": ms_runs,
    "mean_ms_per_row": round(statistics.mean(ms_runs), 2),
    "std_ms_per_row": round(statistics.stdev(ms_runs), 2),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
}}
out_path.write_text(json.dumps({{"v1_otter_B": rec}}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[v1_otter_B] {{rec['mean_ms_per_row']}} +/- {{rec['std_ms_per_row']}} ms/row (peak {{rec['peak_vram_gb']}} GB)", flush=True)
"""


GLINER_BENCH = r"""
import json, statistics, sys
from pathlib import Path
from time import perf_counter
import torch
from gliner import GLiNER

sys.path.insert(0, sys.argv[1])
from legalner_zero.v2.gliner_training import get_label_maps
from legalner_zero.v2.locked_eval import read_jsonl
from train_gliner_v2 import _predict_row_with_context

assert torch.cuda.is_available(), "CUDA GPU required on CUDA_VISIBLE_DEVICES=0"
_init = torch.empty(1, device="cuda:0")
del _init
torch.cuda.synchronize()

test_path = Path(sys.argv[2])
out_path = Path(sys.argv[3])
specs = json.loads(sys.argv[4])
rows = read_jsonl(test_path)
device = torch.device("cuda:0")
label_to_text, text_to_label = get_label_maps("en_desc")
labels = list(label_to_text.values())
results = {{}}

for name, spec in specs.items():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    t_load = perf_counter()
    if "model_dir" in spec:
        model = GLiNER.from_pretrained(spec["model_dir"])
    else:
        model = GLiNER.from_pretrained(spec["hf_repo"], revision=spec["revision"])
    model.to(device).eval()
    load_s = round(perf_counter() - t_load, 3)

    # Warm-up on first 8 segments
    for r in rows[:8]:
        _predict_row_with_context(model, r, labels, text_to_label, context_mode="no_context", min_threshold=0.25)
    torch.cuda.synchronize()

    runs_s = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = perf_counter()
        for r in rows:
            _predict_row_with_context(model, r, labels, text_to_label, context_mode="no_context", min_threshold=0.25)
        torch.cuda.synchronize()
        runs_s.append(round(perf_counter() - t0, 4))

    ms_runs = [round(1000.0 * s / len(rows), 2) for s in runs_s]
    results[name] = {{
        "rows": len(rows),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpus_used": 1,
        "load_seconds": load_s,
        "runs_seconds": runs_s,
        "runs_ms_per_row": ms_runs,
        "mean_ms_per_row": round(statistics.mean(ms_runs), 2),
        "std_ms_per_row": round(statistics.stdev(ms_runs), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
    }}
    del model
    torch.cuda.empty_cache()
    print(f"[GLiNER {{name}}] {{results[name]['mean_ms_per_row']}} +/- {{results[name]['std_ms_per_row']}} ms/row (peak {{results[name]['peak_vram_gb']}} GB)", flush=True)

out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
"""

QWEN_BENCH = r"""
import json, statistics, sys
from pathlib import Path
from time import perf_counter
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, sys.argv[1])
from legalner_zero.v2.gollie_training import build_gollie_messages_for_context
from legalner_zero.v2.locked_eval import read_jsonl
from run_t58_diagnostics import LONG_DOC_CUE_RE

assert torch.cuda.is_available(), "CUDA GPU required on CUDA_VISIBLE_DEVICES=0"
_init = torch.empty(1, device="cuda:0")
del _init
torch.cuda.synchronize()

test_path = Path(sys.argv[2])
adapter_dir = Path(sys.argv[3])
out_path = Path(sys.argv[4])
rows = read_jsonl(test_path)
results = {{}}

def bench_qwen(name, base_model, ad_dir, target_rows, batch_size=8):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    t_load = perf_counter()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(str(ad_dir) if ad_dir else base_model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb, device_map={{"": 0}}, torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=True)
    if ad_dir is not None:
        model = PeftModel.from_pretrained(model, str(ad_dir))
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    load_s = round(perf_counter() - t_load, 3)

    prompts = [tok.apply_chat_template(build_gollie_messages_for_context(r, context_mode="heading_only"), tokenize=False, add_generation_prompt=True) for r in target_rows]
    ordered = sorted(prompts, key=len)

    def run_pass(plist):
        def _gen(chunk):
            try:
                inp = tok(chunk, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    model.generate(**inp, do_sample=False, max_new_tokens=512, pad_token_id=tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                mid = max(1, len(chunk) // 2)
                _gen(chunk[:mid])
                _gen(chunk[mid:])
        for i in range(0, len(plist), batch_size):
            _gen(plist[i : i + batch_size])

    # Warm-up on 8 rows
    run_pass(ordered[:8])
    torch.cuda.synchronize()
    runs_s = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = perf_counter()
        run_pass(ordered)
        torch.cuda.synchronize()
        runs_s.append(round(perf_counter() - t0, 4))
    ms_runs = [round(1000.0 * s / len(rows), 2) for s in runs_s]
    rec = {{
        "rows_evaluated": len(target_rows),
        "rows_total": len(rows),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpus_used": 1,
        "load_seconds": load_s,
        "runs_seconds": runs_s,
        "runs_ms_per_row": ms_runs,
        "mean_ms_per_row": round(statistics.mean(ms_runs), 2),
        "std_ms_per_row": round(statistics.stdev(ms_runs), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
    }}
    del model
    torch.cuda.empty_cache()
    print(f"[{{name}}] {{rec['mean_ms_per_row']}} +/- {{rec['std_ms_per_row']}} ms/row (peak {{rec['peak_vram_gb']}} GB)", flush=True)
    return rec

results["M2"] = bench_qwen("M2", "Qwen/Qwen2.5-3B-Instruct", adapter_dir, rows, batch_size=8)
out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
results["B2"] = bench_qwen("B2", "Qwen/Qwen2.5-14B-Instruct", None, rows, batch_size=4)
out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
"""

M3_E2E_BENCH = r"""
import json, statistics, sys
from pathlib import Path
from time import perf_counter
import torch
from gliner import GLiNER
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, sys.argv[1])
from legalner_zero.v2.gliner_training import get_label_maps
from legalner_zero.v2.gollie_training import build_gollie_messages_for_context, decode_and_project_gollie_output
from legalner_zero.v2.locked_eval import read_jsonl
from train_gliner_v2 import _predict_row_with_context
from run_t58_diagnostics import LONG_DOC_CUE_RE, build_m3_surgical_rows

assert torch.cuda.is_available(), "CUDA GPU required on CUDA_VISIBLE_DEVICES=0"
_init = torch.empty(1, device="cuda:0")
del _init
torch.cuda.synchronize()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(0)

test_path = Path(sys.argv[2])
m1_dir = Path(sys.argv[3])
adapter_dir = Path(sys.argv[4])
out_path = Path(sys.argv[5])
rows = read_jsonl(test_path)
device = torch.device("cuda:0")
label_to_text, text_to_label = get_label_maps("en_desc")
labels = list(label_to_text.values())
th = {{"CO_QUAN": 0.60, "VAN_BAN": 0.45}}

# Load BOTH M1-full AND M2 simultaneously resident in GPU VRAM (true deployment footprint)
tok_cfg_path = m1_dir / "tokenizer_config.json"
if tok_cfg_path.exists():
    tc = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    if isinstance(tc.get("extra_special_tokens"), list):
        tc.pop("extra_special_tokens")
        tok_cfg_path.write_text(json.dumps(tc, ensure_ascii=False, indent=2), encoding="utf-8")

t_load = perf_counter()
m1_model = GLiNER.from_pretrained(str(m1_dir)).to(device).eval()
torch.cuda.synchronize()
vram_after_m1 = round(torch.cuda.memory_allocated(0) / (1024**3), 3)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
m2_base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", quantization_config=bnb, device_map={{"": 0}}, torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=True)
m2_model = PeftModel.from_pretrained(m2_base, str(adapter_dir))
m2_model.eval()
if getattr(m2_model, "generation_config", None) is not None:
    m2_model.generation_config.do_sample = False
    for attr in ("temperature", "top_p", "top_k"):
        if hasattr(m2_model.generation_config, attr):
            setattr(m2_model.generation_config, attr, None)
torch.cuda.synchronize()
load_s = round(perf_counter() - t_load, 3)
vram_after_both = round(torch.cuda.memory_allocated(0) / (1024**3), 3)

def run_m3_e2e_pass(target_rows, batch_size=8):
    # Stage 1: M1-full on every segment
    m1_preds = []
    cued = []
    for r in target_rows:
        raw_ents = _predict_row_with_context(m1_model, r, labels, text_to_label, context_mode="no_context", min_threshold=0.25)
        kept = [e for e in raw_ents if float(e.get("score", 1.0)) >= th[e["label"]]]
        m1_preds.append({{"segment_id": r["segment_id"], "text": r["text"], "entities": kept}})
        if LONG_DOC_CUE_RE.search(r["text"]):
            cued.append(r)

    # Stage 2: M2 strictly on cued segments
    m2_by_id = {{r["segment_id"]: {{"segment_id": r["segment_id"], "text": r["text"], "entities": []}} for r in target_rows}}
    if cued:
        prompts = {{r["segment_id"]: tok.apply_chat_template(build_gollie_messages_for_context(r, context_mode="heading_only"), tokenize=False, add_generation_prompt=True) for r in cued}}
        ordered = sorted(cued, key=lambda r: (len(prompts[r["segment_id"]]), r["segment_id"]))
        def _gen(chunk):
            try:
                inp = tok([prompts[r["segment_id"]] for r in chunk], return_tensors="pt", padding=True).to(m2_model.device)
                plen = inp["input_ids"].shape[1]
                with torch.no_grad():
                    out = m2_model.generate(**inp, do_sample=False, max_new_tokens=512, pad_token_id=tok.pad_token_id)
                for r, seq in zip(chunk, out, strict=True):
                    ro = tok.decode(seq[plen:], skip_special_tokens=True)
                    m2_by_id[r["segment_id"]]["entities"] = decode_and_project_gollie_output(ro, r["text"], apply_view3=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                mid = max(1, len(chunk) // 2)
                _gen(chunk[:mid])
                _gen(chunk[mid:])
        for i in range(0, len(ordered), batch_size):
            _gen(ordered[i : i + batch_size])

    # Stage 3: Surgical graft of >12-token M2 spans
    merged, stats = build_m3_surgical_rows(m1_preds, [m2_by_id[r["segment_id"]] for r in target_rows])
    return merged, stats

# Warm-up end-to-end on 8 segments
run_m3_e2e_pass(rows[:8])
torch.cuda.synchronize()

runs_s = []
last_stats = None
for _ in range(3):
    torch.cuda.synchronize()
    t0 = perf_counter()
    _, last_stats = run_m3_e2e_pass(rows)
    torch.cuda.synchronize()
    runs_s.append(round(perf_counter() - t0, 4))

ms_runs = [round(1000.0 * s / len(rows), 2) for s in runs_s]
rec = {{
    "rows": len(rows),
    "cued_rows_for_m2": int(last_stats["cued_segments"]),
    "output_entities_count": int(last_stats["entities_total"]),
    "measured_end_to_end": True,
    "both_models_resident_vram": True,
    "gpu_name": torch.cuda.get_device_name(0),
    "gpus_used": 1,
    "load_seconds": load_s,
    "vram_after_m1_gb": vram_after_m1,
    "vram_after_both_loaded_gb": vram_after_both,
    "runs_seconds": runs_s,
    "runs_ms_per_row": ms_runs,
    "mean_ms_per_row": round(statistics.mean(ms_runs), 2),
    "std_ms_per_row": round(statistics.stdev(ms_runs), 2),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
}}
out_path.write_text(json.dumps({{"M3-surgical": rec}}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[M3-surgical E2E] {{rec['mean_ms_per_row']}} +/- {{rec['std_ms_per_row']}} ms/row (loaded={{vram_after_both}} GB, peak={{rec['peak_vram_gb']}} GB, ents={{rec['output_entities_count']}})", flush=True)
"""


def main() -> None:
    save_status()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    test_path = find_input("tier_a_test120.jsonl")
    m1_dir = unpack_zip("gliner_v2_full_best.zip", Path("/tmp/m1_full"))
    adapter_hits = sorted(glob.glob("/kaggle/input/**/adapter_model.safetensors", recursive=True))
    assert adapter_hits, "Missing adapter_model.safetensors under /kaggle/input"
    best_hits = [p for p in adapter_hits if "best_adapter" in p]
    m2_adapter = Path(best_hits[0] if best_hits else adapter_hits[0]).parent
    log(f"Using M2 adapter: {{m2_adapter}}")

    gliner_specs = {{
        "B1": dict(LOCK["systems"]["B1"]["model"]),
        "M1-full": {{"model_dir": str(m1_dir)}},
    }}
    if INCLUDE_CASE_AUG:
        aug_dir = unpack_zip("gliner_v2_case_aug_best.zip", Path("/tmp/m1_case_aug"))
        gliner_specs["M1-case-aug"] = {{"model_dir": str(aug_dir)}}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="legalner-t60-") as directory:
        root = Path(directory)
        pkg_root = root / "legalner_zero"
        (pkg_root / "v2").mkdir(parents=True)
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        for rel, src in {sources!r}.items():
            dest = pkg_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src, encoding="utf-8")
        (root / "train_gliner_v2.py").write_text({train_gliner_source!r}, encoding="utf-8")
        (root / "run_t58_diagnostics.py").write_text({diag_source!r}, encoding="utf-8")

        o_script = root / "bench_otter.py"
        o_script.write_text(OTTER_BENCH, encoding="utf-8")
        g_script = root / "bench_gliner.py"
        g_script.write_text(GLINER_BENCH, encoding="utf-8")
        q_script = root / "bench_qwen.py"
        q_script.write_text(QWEN_BENCH, encoding="utf-8")
        m3_script = root / "bench_m3_e2e.py"
        m3_script.write_text(M3_E2E_BENCH, encoding="utf-8")

        o_out = OUT_DIR / "_otter_latency.json"
        g_out = OUT_DIR / "_gliner_latency.json"
        q_out = OUT_DIR / "_qwen_latency.json"
        m3_out = OUT_DIR / "_m3_e2e_latency.json"
        env = dict(os.environ)
        env["PYTHONPATH"] = directory
        env["CUDA_VISIBLE_DEVICES"] = "0"

        if not M3_E2E_ONLY:
            # Phase 1: v1 Otter B on Kaggle native transformers 5.x (before any downgrade!)
            STATUS["state"] = "benchmarking_otter"
            save_status()
            subprocess.run([sys.executable, str(o_script), directory, str(test_path), str(o_out), json.dumps(NER_AB)], check=True, env=env)
            o_res = json.loads(o_out.read_text(encoding="utf-8"))
            log("Phase 1 (v1_otter_B) done")

            # Phase 2: GLiNER (B1, M1-full, M1-case-aug) in isolated protobuf>=7 venv on native transformers 5.x
            STATUS["state"] = "benchmarking_gliner"
            save_status()
            venv_py = bootstrap_gliner_venv()
            subprocess.run([str(venv_py), str(g_script), directory, str(test_path), str(g_out), json.dumps(gliner_specs)], check=True, env=env)
            g_res = json.loads(g_out.read_text(encoding="utf-8"))
            log("Phase 2 (GLiNER B1/M1-full/M1-case-aug) done")

        # Phase 3: Install transformers<5 + bitsandbytes + peft for Qwen 4-bit (and M3 E2E)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "transformers>=4.46.0,<5", "accelerate>=0.34.0", "bitsandbytes>=0.45.0", "peft>=0.13.0"],
            check=True, timeout=600,
        )

        if not M3_E2E_ONLY:
            STATUS["state"] = "benchmarking_qwen"
            save_status()
            subprocess.run([sys.executable, str(q_script), directory, str(test_path), str(m2_adapter), str(q_out)], check=True, env=env)
            q_res = json.loads(q_out.read_text(encoding="utf-8"))
            log("Phase 3 (Qwen M2/B2) done")

        # Phase 4: True end-to-end M3-surgical (BOTH M1-full and M2 resident simultaneously in cuda:0 VRAM!)
        STATUS["state"] = "benchmarking_m3_e2e"
        save_status()
        venv_py = bootstrap_gliner_venv()
        subprocess.run([str(venv_py), str(m3_script), directory, str(test_path), str(m1_dir), str(m2_adapter), str(m3_out)], check=True, env=env)
        m3_res = json.loads(m3_out.read_text(encoding="utf-8"))
        log("Phase 4 (M3-surgical true E2E) done")

        if M3_E2E_ONLY:
            final = {{
                "task": "T60_m3_surgical_true_e2e_latency",
                "benchmark_input": "tier_a_test120.jsonl",
                "rows": 120,
                "warmup_rows": 8,
                "timed_runs": 3,
                "hardware": {{"cuda_visible_devices": "0", "gpu_name": m3_res["M3-surgical"]["gpu_name"]}},
                "systems": {{"M3-surgical": m3_res["M3-surgical"]}},
            }}
            (OUT_DIR / "m3_surgical_e2e_3runs.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
            m3_out.unlink()
            STATUS["results"] = final
        else:
            final = {{
                "task": "T60_standardized_3run_latency",
                "benchmark_input": "tier_a_test120.jsonl",
                "rows": 120,
                "warmup_rows": 8,
                "timed_runs": 3,
                "hardware": {{"cuda_visible_devices": "0", "gpu_name": g_res["M1-full"]["gpu_name"]}},
                "systems": {{
                    "v1_otter_B": o_res["v1_otter_B"],
                    "B1": g_res["B1"],
                    "M1-full": g_res["M1-full"],
                    **({{"M1-case-aug": g_res["M1-case-aug"]}} if "M1-case-aug" in g_res else {{}}),
                    "M2": q_res["M2"],
                    "B2": q_res["B2"],
                    "M3-surgical": m3_res["M3-surgical"],
                }},
            }}
            (OUT_DIR / "ner_latency_3runs.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
            o_out.unlink()
            g_out.unlink()
            q_out.unlink()
            m3_out.unlink()
            STATUS["results"] = final

    STATUS["state"] = "completed"
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    save_status()
    log(f"Completed T60 in {{STATUS['total_wall_seconds']}}s")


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
    parser.add_argument("--m1-full-kernel", default="pengunins/legalner-v2-m1-full")
    parser.add_argument("--m2-adapter-kernel", default="abcdefgh234/legalner-v2-gollie-m2-b2")
    parser.add_argument("--m1-case-aug-kernel", default=None)
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--ner-ab-config", type=Path, default=Path("configs/ner_ab.json"))
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--m3-e2e-only", action="store_true", help="Run only true end-to-end M3-surgical (both M1 & M2 resident)")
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
        "v2/gollie_training.py",
        "v2/locked_eval.py",
    )
    sources = {rel: (root / "src/legalner_zero" / rel).read_text(encoding="utf-8") for rel in rel_files}
    train_gliner_source = (root / "scripts/v2/train_gliner_v2.py").read_text(encoding="utf-8")
    diag_source = (root / "scripts/v2/run_t58_diagnostics.py").read_text(encoding="utf-8")
    code = build_kaggle_t60_script(
        sources,
        train_gliner_source,
        diag_source,
        args.lock.read_text(encoding="utf-8"),
        args.ner_ab_config.read_text(encoding="utf-8"),
        code_ref=code_ref,
        include_case_aug=bool(args.m1_case_aug_kernel),
        m3_e2e_only=bool(args.m3_e2e_only),
    )
    compile(code, "<kaggle_t60_latency>", "exec")

    kernel_sources = [args.m1_full_kernel, args.m2_adapter_kernel]
    if args.m1_case_aug_kernel:
        kernel_sources.append(args.m1_case_aug_kernel)

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_t60_latency.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.eval_inputs_dataset],
        "kernel_sources": kernel_sources,
        "competition_sources": [],
        "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-t60-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.dry_run:
            print(f"Dry-run OK: packaged {len(code)} chars for {args.kernel} (case_aug={bool(args.m1_case_aug_kernel)})")
            return
        subprocess.run(
            [args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator],
            check=True,
        )


if __name__ == "__main__":
    main()
