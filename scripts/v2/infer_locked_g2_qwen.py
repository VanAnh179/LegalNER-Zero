"""Gate 2 locked inference for the Qwen GoLLIE family (M2 QLoRA and B2 14B 0-shot ceiling).

Reads configs/v2/locked_eval_g2.json, verifies every label-free eval input (and M2's locked LoRA adapter SHA-256),
runs greedy K=0 decoding once per (system, input) with length-sorted batching, projects both raw and +View 3 spans
from the same raw_output, logs per-run timing/VRAM, and finishes with SHA256SUMS.txt. Refuses a non-empty output
directory so a locked run cannot overwrite an earlier one.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

from legalner_zero.v2.gollie_training import (
    build_gollie_messages_for_context,
    decode_and_project_gollie_output,
    format_gollie_target_json,
)
from legalner_zero.v2.locked_eval import (
    load_locked_config,
    sha256_file,
    verify_inputs,
    write_jsonl,
    write_sha256sums,
)
from legalner_zero.v2.score_extended import check_file

M2_DEFAULT_INPUTS = (
    ("tier_a", "dev40"),
    ("tier_a", "test120"),
    ("tier_c", "intlawner_test"),
    ("tier_b", "pap_ner_test_2000"),
    ("tier_b", "pap_ner_mt_200"),
)

B2_DEFAULT_INPUTS = (
    ("tier_a", "dev40"),
    ("tier_a", "test120"),
    ("tier_c", "intlawner_test"),
    ("tier_b", "pap_ner_test_2000"),
)

STRATIFIED_SEED = 20261213


def select_stratified_subset(
    rows: list[dict],
    target_size: int = 500,
    *,
    seed: int = STRATIFIED_SEED,
    n_bins: int = 4,
) -> list[dict]:
    """Deterministically sample a label-free length-stratified subset preserving original relative order."""
    if target_size >= len(rows):
        return list(rows)
    if target_size <= 0:
        return []

    indexed = sorted(range(len(rows)), key=lambda i: (len(rows[i]["text"]), rows[i]["segment_id"]))
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    for rank, idx in enumerate(indexed):
        b = min(n_bins - 1, (rank * n_bins) // len(indexed))
        bins[b].append(idx)

    rng = random.Random(seed)
    base_take = target_size // n_bins
    rem = target_size % n_bins
    chosen: list[int] = []
    leftovers: list[int] = []

    for b_idx, bucket in enumerate(bins):
        want = base_take + (1 if b_idx < rem else 0)
        shuffled = list(bucket)
        rng.shuffle(shuffled)
        take = min(want, len(shuffled))
        chosen.extend(shuffled[:take])
        leftovers.extend(shuffled[take:])

    if len(chosen) < target_size:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: target_size - len(chosen)])

    chosen_set = set(chosen)
    return [row for i, row in enumerate(rows) if i in chosen_set]


def verify_locked_adapter(adapter_dir: Path, system: dict) -> dict[str, str]:
    """Verify M2 locked LoRA adapter files against configs/v2/locked_eval_g2.json SHA-256 digests."""
    spec = system.get("adapter")
    if not spec:
        return {}
    sf_path = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not sf_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(f"M2 adapter_dir missing safetensors/config: {adapter_dir}")
    sf_sha = sha256_file(sf_path)
    cfg_sha = sha256_file(cfg_path)
    if sf_sha != spec["adapter_model_sha256"]:
        raise ValueError(f"M2 adapter_model.safetensors SHA-256 {sf_sha} != locked {spec['adapter_model_sha256']}")
    if cfg_sha != spec["adapter_config_sha256"]:
        raise ValueError(f"M2 adapter_config.json SHA-256 {cfg_sha} != locked {spec['adapter_config_sha256']}")
    return {
        "adapter_dir": str(adapter_dir),
        "adapter_model_sha256": sf_sha,
        "adapter_config_sha256": cfg_sha,
    }


def project_raw_and_view3(rows: list[dict], raw_outputs: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """Project raw_output strings into locked score_extended JSONL rows for both raw and +View 3."""
    raw_rows: list[dict] = []
    v3_rows: list[dict] = []
    for row in rows:
        sid = row["segment_id"]
        raw_out = raw_outputs[sid]
        is_hdr = str(row.get("section_id", "")).endswith(":preamble")
        ents_raw = decode_and_project_gollie_output(
            raw_out,
            row["text"],
            apply_view3=False,
            is_document_header=is_hdr,
        )
        ents_v3 = decode_and_project_gollie_output(
            raw_out,
            row["text"],
            apply_view3=True,
            is_document_header=is_hdr,
        )
        raw_rows.append({"segment_id": sid, "text": row["text"], "entities": ents_raw, "raw_output": raw_out})
        v3_rows.append({"segment_id": sid, "text": row["text"], "entities": ents_v3, "raw_output": raw_out})
    return raw_rows, v3_rows


def _configure_greedy(model) -> None:
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_cfg, attr):
                setattr(gen_cfg, attr, None)


def load_qwen_system(system: dict, adapter_dir: Path | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_model = system["base_model"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok_src = str(adapter_dir) if (adapter_dir and (adapter_dir / "tokenizer_config.json").is_file()) else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Place 3B M2 cleanly on cuda:0; spread 14B B2 across available GPUs with device_map="auto".
    is_small = "3b" in base_model.lower()
    device_map = {"": 0} if (is_small and torch.cuda.is_available()) else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    _configure_greedy(model)
    return model, tokenizer


def run_length_sorted_generation(
    model,
    tokenizer,
    rows: list[dict],
    *,
    context_mode: str,
    batch_size: int,
    max_new_tokens: int,
    label: str,
    existing_raw: dict[str, str] | None = None,
    checkpoint_path: Path | None = None,
    deadline_monotonic: float | None = None,
) -> tuple[dict[str, str], dict]:
    """Decode rows with greedy length-sorted batching, OOM fallback, and optional incremental checkpointing."""
    import torch

    raw_outputs: dict[str, str] = dict(existing_raw or {})
    pending = [r for r in rows if r["segment_id"] not in raw_outputs]

    t0 = perf_counter()
    if torch.cuda.is_available():
        for dev_i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(dev_i)

    prompts_by_id: dict[str, str] = {}
    for row in pending:
        msgs = build_gollie_messages_for_context(row, context_mode=context_mode)
        prompts_by_id[row["segment_id"]] = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    # Sort pending rows by prompt length to minimize padding waste (greedy decoding is batch-invariant).
    pending_sorted = sorted(pending, key=lambda r: (len(prompts_by_id[r["segment_id"]]), r["segment_id"]))
    oom_fallbacks = 0
    timed_out = False
    decoded_new = 0

    def _decode_chunk(chunk_rows: list[dict]) -> dict[str, str]:
        chunk_prompts = [prompts_by_id[r["segment_id"]] for r in chunk_rows]
        inputs = tokenizer(chunk_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        out_chunk: dict[str, str] = {}
        for row, seq in zip(chunk_rows, outputs, strict=True):
            out_chunk[row["segment_id"]] = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        return out_chunk

    def _decode_with_fallback(chunk_rows: list[dict]) -> dict[str, str]:
        nonlocal oom_fallbacks
        try:
            return _decode_chunk(chunk_rows)
        except torch.cuda.OutOfMemoryError:
            oom_fallbacks += 1
            torch.cuda.empty_cache()
            if len(chunk_rows) == 1:
                raise
            mid = max(1, len(chunk_rows) // 2)
            left = _decode_with_fallback(chunk_rows[:mid])
            right = _decode_with_fallback(chunk_rows[mid:])
            return {**left, **right}

    ckpt_handle = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_handle = checkpoint_path.open("a", encoding="utf-8", newline="\n")

    try:
        for start in range(0, len(pending_sorted), batch_size):
            if deadline_monotonic is not None and perf_counter() >= deadline_monotonic:
                timed_out = True
                print(f"[{label}] reached time budget at {decoded_new}/{len(pending_sorted)} new rows", flush=True)
                break
            chunk = pending_sorted[start : start + batch_size]
            chunk_res = _decode_with_fallback(chunk)
            raw_outputs.update(chunk_res)
            decoded_new += len(chunk_res)
            if ckpt_handle is not None:
                for sid, raw_str in chunk_res.items():
                    ckpt_handle.write(json.dumps({"segment_id": sid, "raw_output": raw_str}, ensure_ascii=False) + "\n")
                if decoded_new % (batch_size * 10) < batch_size or start + batch_size >= len(pending_sorted):
                    ckpt_handle.flush()

            if decoded_new % max(40, batch_size * 5) < batch_size or start + batch_size >= len(pending_sorted):
                elapsed = perf_counter() - t0
                eta = elapsed * (len(pending_sorted) - decoded_new) / max(decoded_new, 1)
                print(
                    f"[{label}] {decoded_new}/{len(pending_sorted)} (reused={len(rows) - len(pending)}) "
                    f"elapsed={elapsed:.1f}s eta={eta:.1f}s oom_fb={oom_fallbacks}",
                    flush=True,
                )
    finally:
        if ckpt_handle is not None:
            ckpt_handle.close()

    elapsed = round(perf_counter() - t0, 3)
    peak_gb = 0.0
    if torch.cuda.is_available():
        peak_gb = round(
            max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / (1024**3), 3
        )
    stats = {
        "rows_total": len(rows),
        "rows_reused": len(rows) - len(pending),
        "rows_decoded_new": decoded_new,
        "seconds": elapsed,
        "ms_per_new_row": round(1000.0 * elapsed / decoded_new, 1) if decoded_new else 0.0,
        "oom_fallbacks": oom_fallbacks,
        "peak_vram_gb": peak_gb,
        "timed_out": timed_out,
    }
    return raw_outputs, stats


def _write_and_verify_pair(
    out_dir: Path,
    tier: str,
    input_name: str,
    system_name: str,
    context_mode: str,
    rows: list[dict],
    raw_outputs: dict[str, str],
) -> dict:
    raw_rows, v3_rows = project_raw_and_view3(rows, raw_outputs)
    base = out_dir / "predictions" / tier / input_name
    raw_path = base / f"{system_name}__{context_mode}__raw.jsonl"
    v3_path = base / f"{system_name}__{context_mode}__view3.jsonl"
    write_jsonl(raw_path, raw_rows)
    write_jsonl(v3_path, v3_rows)

    chk_raw = check_file(raw_path)
    chk_v3 = check_file(v3_path)
    if chk_raw["problems"]:
        raise RuntimeError(f"Offset/format problem in {raw_path}: {chk_raw['problems']}")
    if chk_v3["problems"]:
        raise RuntimeError(f"Offset/format problem in {v3_path}: {chk_v3['problems']}")

    return {
        "raw_file": raw_path.relative_to(out_dir).as_posix(),
        "view3_file": v3_path.relative_to(out_dir).as_posix(),
        "entities_raw": sum(len(r["entities"]) for r in raw_rows),
        "entities_view3": sum(len(r["entities"]) for r in v3_rows),
    }


def _runtime_environment() -> dict:
    env = {"python": platform.python_version()}
    try:
        import bitsandbytes as bnb
        import peft
        import torch
        import transformers

        env.update(
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu_count": torch.cuda.device_count(),
                "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "transformers": transformers.__version__,
                "bitsandbytes": getattr(bnb, "__version__", "unknown"),
                "peft": peft.__version__,
            }
        )
    except Exception:
        pass
    return env


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("configs/v2/locked_eval_g2.json"))
    parser.add_argument("--inputs-dir", required=True, type=Path)
    parser.add_argument("--system", required=True, choices=("M2", "B2"))
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Locked M2 best_adapter directory")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--b2-pap-mode",
        choices=("stratified_500", "full_2000_first_500"),
        default="full_2000_first_500",
        help="For B2 on PAP_NER: run only 500 stratified rows, or run 500 first then complete all 2000.",
    )
    parser.add_argument(
        "--time-budget-seconds",
        type=float,
        default=37800.0,
        help="Wall-clock safety budget (default 10.5h for Kaggle 12h limit) before finalizing SHA256SUMS.txt.",
    )
    parser.add_argument("--code-ref", default=os.environ.get("LEGALNER_CODE_REF", "unknown"))
    parser.add_argument("--dry-run", action="store_true", help="Verify lock, inputs, K=0 purity and projection without GPU")
    args = parser.parse_args(argv)

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty: the locked run has already been made")

    t_total = perf_counter()
    deadline = t_total + args.time_budget_seconds if args.time_budget_seconds > 0 else None

    config = load_locked_config(args.lock)
    rows_by_input = verify_inputs(config, args.inputs_dir)
    system = config["systems"][args.system]
    context_mode = system["context_mode"]
    max_new_tokens = int(system["decoding"]["max_new_tokens"])

    adapter_info: dict[str, str] = {}
    if args.system == "M2":
        if not args.dry_run or args.adapter_dir is not None:
            if args.adapter_dir is None:
                raise SystemExit("M2 requires --adapter-dir pointing to the locked T49 best_adapter")
            adapter_info = verify_locked_adapter(args.adapter_dir, system)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_raw: dict[str, str] = {}
    timing_records: list[dict] = []

    manifest = {
        "lock_version": config["version"],
        "lock_sha256": sha256_file(args.lock),
        "code_ref": args.code_ref,
        "system": args.system,
        "base_model": system["base_model"],
        "adapter": adapter_info or None,
        "context_mode": context_mode,
        "decoding": system["decoding"],
        "batch_size": args.batch_size,
        "b2_pap_mode": args.b2_pap_mode if args.system == "B2" else None,
        "dry_run": args.dry_run,
        "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": _runtime_environment(),
        "runs": [],
    }

    if args.dry_run:
        # Validate K=0 purity on every target input and emit empty dry-run predictions to verify full pipeline.
        plan = M2_DEFAULT_INPUTS if args.system == "M2" else B2_DEFAULT_INPUTS
        for tier, input_name in plan:
            rows = rows_by_input[input_name]
            for row in rows:
                build_gollie_messages_for_context(row, context_mode=context_mode)
                cache_raw.setdefault(row["segment_id"], format_gollie_target_json([]))
            written = _write_and_verify_pair(
                args.out_dir, tier, input_name, args.system, context_mode, rows, cache_raw
            )
            rec = {
                "tier": tier,
                "input": input_name,
                "system": args.system,
                "context_mode": context_mode,
                "rows": len(rows),
                "seconds": 0.0,
                "ms_per_row": 0.0,
                **written,
            }
            timing_records.append(rec)
            manifest["runs"].append(rec)

        if args.system == "B2":
            sub500 = select_stratified_subset(rows_by_input["pap_ner_test_2000"], 500, seed=STRATIFIED_SEED)
            written500 = _write_and_verify_pair(
                args.out_dir, "tier_b", "pap_ner_b2_500", args.system, context_mode, sub500, cache_raw
            )
            manifest["pap_ner_b2_500"] = {"rows": len(sub500), "seed": STRATIFIED_SEED, **written500}
    else:
        t_load = perf_counter()
        model, tokenizer = load_qwen_system(system, args.adapter_dir if args.system == "M2" else None)
        manifest["model_load_seconds"] = round(perf_counter() - t_load, 2)
        print(
            f"[loaded {args.system}] {system['base_model']} in {manifest['model_load_seconds']}s",
            flush=True,
        )

        def _execute_split(tier: str, input_name: str, rows: list[dict], *, ckpt_name: str | None = None) -> dict:
            nonlocal cache_raw
            ckpt = (args.out_dir / "_checkpoints" / ckpt_name) if ckpt_name else None
            cache_raw, stats = run_length_sorted_generation(
                model,
                tokenizer,
                rows,
                context_mode=context_mode,
                batch_size=args.batch_size,
                max_new_tokens=max_new_tokens,
                label=f"{args.system}/{tier}/{input_name}",
                existing_raw=cache_raw,
                checkpoint_path=ckpt,
                deadline_monotonic=deadline,
            )
            if stats["timed_out"]:
                return {
                    "tier": tier,
                    "input": input_name,
                    "system": args.system,
                    "context_mode": context_mode,
                    "completed": False,
                    **stats,
                }
            written = _write_and_verify_pair(
                args.out_dir, tier, input_name, args.system, context_mode, rows, cache_raw
            )
            rec = {
                "tier": tier,
                "input": input_name,
                "system": args.system,
                "context_mode": context_mode,
                "completed": True,
                "rows": len(rows),
                "ms_per_row": round(1000.0 * stats["seconds"] / max(len(rows), 1), 1),
                **stats,
                **written,
            }
            timing_records.append(rec)
            manifest["runs"].append(rec)
            write_jsonl(args.out_dir / "inference_timing.jsonl", timing_records)
            print(
                f"[done {args.system}/{tier}/{input_name}] rows={len(rows)} "
                f"raw_ents={written['entities_raw']} v3_ents={written['entities_view3']} "
                f"time={stats['seconds']}s ({rec['ms_per_row']} ms/row)",
                flush=True,
            )
            return rec

        if args.system == "M2":
            for tier, input_name in M2_DEFAULT_INPUTS:
                rec = _execute_split(tier, input_name, rows_by_input[input_name], ckpt_name=f"M2_{input_name}.jsonl")
                if not rec["completed"]:
                    manifest["partial_stop_reason"] = f"time_budget_reached_during_{input_name}"
                    break
        else:
            # B2 order: Tier A (dev40, test120) -> Tier C (intlawner_test) -> Tier B (500 stratified FIRST -> full 2000).
            stopped = False
            for tier, input_name in (("tier_a", "dev40"), ("tier_a", "test120"), ("tier_c", "intlawner_test")):
                rec = _execute_split(tier, input_name, rows_by_input[input_name], ckpt_name=f"B2_{input_name}.jsonl")
                if not rec["completed"]:
                    manifest["partial_stop_reason"] = f"time_budget_reached_during_{input_name}"
                    stopped = True
                    break

            if not stopped:
                pap_2000 = rows_by_input["pap_ner_test_2000"]
                sub500 = select_stratified_subset(pap_2000, 500, seed=STRATIFIED_SEED)
                rec500 = _execute_split("tier_b", "pap_ner_b2_500", sub500, ckpt_name="B2_pap_ner_test_2000.jsonl")
                manifest["pap_ner_b2_500"] = {"rows": len(sub500), "seed": STRATIFIED_SEED, "completed": rec500["completed"]}
                if rec500["completed"] and args.b2_pap_mode == "full_2000_first_500":
                    rec2000 = _execute_split(
                        "tier_b", "pap_ner_test_2000", pap_2000, ckpt_name="B2_pap_ner_test_2000.jsonl"
                    )
                    if not rec2000["completed"]:
                        manifest["partial_stop_reason"] = "time_budget_reached_during_pap_ner_test_2000_after_b2_500"

    # Remove temporary checkpoint scratch folder before sealing SHA256SUMS.txt if all completed cleanly.
    ckpt_dir = args.out_dir / "_checkpoints"
    if ckpt_dir.is_dir() and "partial_stop_reason" not in manifest:
        for fp in ckpt_dir.glob("*"):
            fp.unlink()
        ckpt_dir.rmdir()

    write_jsonl(args.out_dir / "inference_timing.jsonl", timing_records)
    manifest["total_seconds"] = round(perf_counter() - t_total, 3)
    manifest["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(args.out_dir)
    print(
        f"[finished {args.system}] {len(manifest['runs'])} runs in {manifest['total_seconds']}s -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
