"""Probe whether the View 1 teacher prompt causes missed agencies after a title (T40 follow-up).

Compares, on the same silver segments, the T40 outputs (current prompt) with two prompts run on Kaggle:
A = the prompt before the View 3 v9 task (commit d348c6e), C = the revised prompt in this working tree.
No human labels are used: the probe set is chosen from silver candidates by a v9 rule pattern
("<title> Bộ X" must yield CO_QUAN "Bộ X"), plus random control segments to see over-tagging.

    build   -> outputs/v2/prompt_probe/probe_inputs.json, probe_candidates.jsonl
    push    -> Kaggle kernel that writes raw model text for each variant
    analyze -> probe_report.json from the downloaded kernel output
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from legalner_zero.v2 import guideline_schema as current_schema  # noqa: E402
from legalner_zero.v2.guideline_verifier import aggregate_triview_consensus  # noqa: E402

PRE_VIEW3_COMMIT = "d348c6e"
TITLE_AGENCY_RE = re.compile(r"Bộ trưởng\s+(Bộ\s+[A-ZĐ])")
CONTROL_SEED = 20261214
CONTROLS_PER_STRATUM = 25
VARIANTS = ("A_pre_view3", "C_revised")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _schema_at(commit: str) -> types.ModuleType:
    source = subprocess.run(
        ["git", "show", f"{commit}:src/legalner_zero/v2/guideline_schema.py"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout.decode("utf-8")
    module = types.ModuleType(f"guideline_schema_{commit}")
    exec(compile(source, f"guideline_schema@{commit}", "exec"), module.__dict__)
    return module


def build(args: argparse.Namespace) -> None:
    cands = _read_jsonl(args.candidates_dir / "silver_train_candidates.jsonl")
    cands += _read_jsonl(args.candidates_dir / "silver_dev_candidates.jsonl")
    t40 = {r["segment_id"]: r for r in _read_jsonl(args.t40_dir / "silver_train.jsonl") + _read_jsonl(args.t40_dir / "silver_dev.jsonl")}

    title = [r for r in cands if TITLE_AGENCY_RE.search(r["text"])]
    rest = [r for r in cands if not TITLE_AGENCY_RE.search(r["text"])]
    rng = random.Random(CONTROL_SEED)
    with_ent = rng.sample([r for r in rest if t40[r["segment_id"]]["entities"]], CONTROLS_PER_STRATUM)
    without = rng.sample([r for r in rest if not t40[r["segment_id"]]["entities"]], CONTROLS_PER_STRATUM)
    groups = [("title", r) for r in title] + [("control_with_t40_entities", r) for r in with_ent] + [
        ("control_without_t40_entities", r) for r in without
    ]

    builders = {"A_pre_view3": _schema_at(PRE_VIEW3_COMMIT).build_teacher_zero_shot_messages,
                "C_revised": current_schema.build_teacher_zero_shot_messages}
    variants: dict[str, dict] = {}
    for name, builder in builders.items():
        systems, users = set(), {}
        for _, row in groups:
            messages = builder(row["text"], row.get("heading", ""))
            current_schema.verify_zero_shot_purity(messages)
            assert [m["role"] for m in messages] == ["system", "user"]
            systems.add(messages[0]["content"])
            users[row["segment_id"]] = messages[1]["content"]
        assert len(systems) == 1, f"{name}: system prompt varies across segments"
        variants[name] = {"system": systems.pop(), "users": users}

    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {k: config[k] for k in ("teacher_model", "self_consistency_runs", "temperature", "top_p", "max_new_tokens", "seed")},
        "segments": [{"segment_id": r["segment_id"], "group": g} for g, r in groups],
        "variants": variants,
    }
    (args.out_dir / "probe_inputs.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _write_jsonl(args.out_dir / "probe_candidates.jsonl", [r for _, r in groups])
    print(json.dumps({"groups": Counter(g for g, _ in groups), "system_chars": {k: len(v["system"]) for k, v in variants.items()}}, ensure_ascii=False))


WORKER_SOURCE = r'''
import json, random, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

variant, budget = sys.argv[1], float(sys.argv[2])
work = Path("/kaggle/working")
inputs = json.loads((work / "probe_inputs.json").read_text(encoding="utf-8"))
cfg = inputs["config"]
seed = int(cfg["seed"]) + (0 if variant.startswith("A") else 1)
random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

start = time.monotonic()
tok = AutoTokenizer.from_pretrained(cfg["teacher_model"])
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    cfg["teacher_model"],
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True),
    device_map={"": 0}, torch_dtype=torch.float16, low_cpu_mem_usage=True,
)
model.eval()
print(f"[{variant}] loaded in {time.monotonic() - start:.1f}s", flush=True)

spec = inputs["variants"][variant]
items = []
for seg in inputs["segments"]:
    messages = [{"role": "system", "content": spec["system"]}, {"role": "user", "content": spec["users"][seg["segment_id"]]}]
    items.append((seg["segment_id"], tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)))
items.sort(key=lambda item: len(item[1]))
k = int(cfg["self_consistency_runs"])


def generate(prompts):
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=float(cfg["temperature"]), top_p=float(cfg["top_p"]),
                             num_return_sequences=k, max_new_tokens=int(cfg["max_new_tokens"]), pad_token_id=tok.pad_token_id)
    n = enc["input_ids"].shape[1]
    texts = [tok.decode(seq[n:], skip_special_tokens=True) for seq in out]
    return [texts[i * k:(i + 1) * k] for i in range(len(prompts))]


out_path = work / f"raw_{variant}.jsonl"
gen_start = time.monotonic()
with out_path.open("w", encoding="utf-8") as handle:
    for i in range(0, len(items), 2):
        if time.monotonic() - gen_start > budget:
            print(f"[{variant}] time budget reached after {i} segments", flush=True)
            break
        chunk = items[i:i + 2]
        t0 = time.monotonic()
        try:
            results = generate([p for _, p in chunk])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results = [generate([p])[0] for _, p in chunk]
        for (sid, _), raw in zip(chunk, results):
            handle.write(json.dumps({"segment_id": sid, "raw": raw, "seconds": round(time.monotonic() - t0, 2)}, ensure_ascii=False) + "\n")
        handle.flush()
        print(f"[{variant}] {min(i + 2, len(items))}/{len(items)} ({time.monotonic() - gen_start:.0f}s)", flush=True)
print(f"[{variant}] done in {time.monotonic() - start:.1f}s", flush=True)
'''


def _kernel_source(inputs_json: str, budget_seconds: int) -> str:
    return f'''import json, os, subprocess, sys, time
from pathlib import Path

WORK = Path("/kaggle/working")
START = time.monotonic()
INPUTS = {inputs_json!a}
WORKER = {WORKER_SOURCE!a}
VARIANTS = {list(VARIANTS)!r}


def status(**kw):
    kw["elapsed"] = round(time.monotonic() - START, 1)
    (WORK / "probe_status.json").write_text(json.dumps(kw, indent=2), encoding="utf-8")
    print(json.dumps(kw), flush=True)


status(state="installing")
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "transformers>=4.46.0,<5",
                "accelerate>=0.34.0", "bitsandbytes>=0.45.0"], check=True, timeout=900)
import torch
from huggingface_hub import snapshot_download

(WORK / "probe_inputs.json").write_text(INPUTS, encoding="utf-8")
(WORK / "probe_worker.py").write_text(WORKER, encoding="utf-8")
model_id = json.loads(INPUTS)["config"]["teacher_model"]
status(state="downloading", gpus=torch.cuda.device_count())
snapshot_download(repo_id=model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"])

gpus = torch.cuda.device_count()
assert gpus >= 1, "GPU required"
status(state="generating", gpus=gpus)
procs, codes = [], []
for i, variant in enumerate(VARIANTS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % gpus))
    proc = subprocess.Popen([sys.executable, str(WORK / "probe_worker.py"), variant, "{budget_seconds}"], env=env)
    if gpus >= len(VARIANTS):
        procs.append(proc)
    else:
        codes.append(proc.wait())
codes += [p.wait() for p in procs]
status(state="completed" if not any(codes) else "failed", exit_codes=codes, gpus=gpus)
if any(codes):
    sys.exit(1)
'''


def push(args: argparse.Namespace) -> None:
    inputs_json = (args.out_dir / "probe_inputs.json").read_text(encoding="utf-8")
    code = _kernel_source(inputs_json, args.budget_seconds)
    compile(code, "kernel", "exec")
    assert code.isascii(), "kernel source must be ASCII: the Kaggle CLI reads it with the locale codec on Windows"
    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "probe_prompt_recall.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }
    with TemporaryDirectory(prefix="kaggle-probe-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Packaged {len(code)} chars for {args.kernel}")
        if args.dry_run:
            return
        subprocess.run([args.kaggle_bin, "kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4"], cwd=folder, check=True)


def _parse(raw: str, text: str) -> tuple[list[dict], str]:
    payload = current_schema._extract_json_payload(raw)
    if payload is None:
        return [], "unparseable"
    items = payload.get("entities", []) if isinstance(payload, dict) else payload
    entities = current_schema.parse_json_entity_response(raw, text)
    if entities:
        return entities, "entities"
    return entities, "model_returned_empty" if not items else "spans_not_in_text"


def analyze(args: argparse.Namespace) -> None:
    cands = {r["segment_id"]: r for r in _read_jsonl(args.out_dir / "probe_candidates.jsonl")}
    inputs = json.loads((args.out_dir / "probe_inputs.json").read_text(encoding="utf-8"))
    group_of = {s["segment_id"]: s["group"] for s in inputs["segments"]}
    t40_raw = {r["segment_id"]: r["runs"] for r in _read_jsonl(args.t40_dir / "view1_raw_runs.jsonl") if r["segment_id"] in cands}
    t40_final = {r["segment_id"]: r["entities"] for r in _read_jsonl(args.t40_dir / "silver_train.jsonl") + _read_jsonl(args.t40_dir / "silver_dev.jsonl") if r["segment_id"] in cands}

    runs: dict[str, dict[str, list[list[dict]]]] = {"B_t40": t40_raw}
    run_kinds: dict[str, Counter] = {}
    for variant in VARIANTS:
        rows = {r["segment_id"]: r for r in _read_jsonl(args.kaggle_dir / f"raw_{variant}.jsonl")}
        runs[variant], kinds = {}, Counter()
        for sid, row in rows.items():
            parsed = [_parse(raw, cands[sid]["text"]) for raw in row["raw"]]
            runs[variant][sid] = [ents for ents, _ in parsed]
            kinds.update(kind for _, kind in parsed)
        run_kinds[variant] = kinds

    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    finals: dict[str, dict[str, list[dict]]] = {}
    for variant, by_seg in runs.items():
        finals[variant] = {}
        for sid in common:
            row = cands[sid]
            finals[variant][sid] = aggregate_triview_consensus(
                row["text"], row.get("en_text", ""), by_seg[sid], min_votes=2,
                is_document_header=str(row.get("section_id", "")).endswith(":preamble"),
            )["entities"]
    replay_ok = all(
        [(e["start"], e["end"], e["label"]) for e in finals["B_t40"][sid]] == [(e["start"], e["end"], e["label"]) for e in t40_final[sid]]
        for sid in common
    )

    report: dict = {"segments_compared": len(common), "t40_replay_matches_delivered": replay_ok,
                    "raw_run_kinds": {k: dict(v) for k, v in run_kinds.items()}, "variants": {}}
    for variant, final in finals.items():
        title_ids = [s for s in common if group_of[s] == "title"]
        mentions = covered = 0
        missed_segments = []
        for sid in title_ids:
            starts = {e["start"] for e in final[sid] if e["label"] == "CO_QUAN"}
            hits = [m.start(1) for m in TITLE_AGENCY_RE.finditer(cands[sid]["text"])]
            mentions += len(hits)
            covered += sum(h in starts for h in hits)
            if not any(h in starts for h in hits):
                missed_segments.append(sid)
        stats = {"title_segments": len(title_ids), "title_mentions": mentions, "title_mentions_tagged": covered,
                 "title_segments_with_none_tagged": len(missed_segments),
                 "all_runs_empty_segments": sum(all(not run for run in runs[variant][s]) for s in common)}
        for group in ("title", "control_with_t40_entities", "control_without_t40_entities"):
            ids = [s for s in common if group_of[s] == group]
            labels = Counter(e["label"] for s in ids for e in final[s])
            stats[group] = {"segments": len(ids), "entities": dict(labels), "segments_with_entities": sum(bool(final[s]) for s in ids)}
        report["variants"][variant] = stats

    diffs = []
    for sid in common:
        base = {(e["start"], e["end"], e["label"]) for e in finals["B_t40"][sid]}
        for variant in VARIANTS:
            mine = {(e["start"], e["end"], e["label"]) for e in finals[variant][sid]}
            text = cands[sid]["text"]
            added = sorted((lab, text[s:e]) for s, e, lab in mine - base)
            removed = sorted((lab, text[s:e]) for s, e, lab in base - mine)
            if added or removed:
                diffs.append({"segment_id": sid, "group": group_of[sid], "variant": variant, "added": added, "removed": removed})
    report["diffs_vs_t40"] = diffs
    (args.out_dir / "probe_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "diffs_vs_t40"}, ensure_ascii=False, indent=2))
    print(f"{len(diffs)} segment/variant diffs vs T40 written to probe_report.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "push", "analyze"))
    parser.add_argument("--candidates-dir", type=Path, default=ROOT / "outputs/v2/silver_candidates")
    parser.add_argument("--t40-dir", type=Path, required=True, help="T40 silver_distilled folder (with view1_raw_runs.jsonl)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v2/distill_qwen14b_0shot.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/v2/prompt_probe")
    parser.add_argument("--kaggle-dir", type=Path, default=ROOT / "outputs/v2/prompt_probe/kaggle_output")
    parser.add_argument("--kernel", default="")
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument("--budget-seconds", type=int, default=3000, help="Generation time cap per variant")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    {"build": build, "push": push, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
