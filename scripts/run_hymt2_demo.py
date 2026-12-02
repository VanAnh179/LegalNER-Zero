"""Run the Hy-MT2 HY_TERMS entity-correction demo pipeline on the 20 T22 segments.

Supports:
- `--dry-run`: runs deterministic filtering, suspected-error detection, and
  HY_TERMS prompt generation on CPU without loading Hy-MT2.
- `--model-dir <path>`: runs at most 1 HY_TERMS re-translation per triggered
  segment using HF transformers (greedy, FP16 on CUDA, repetition_penalty=1.05),
  validates preservation of numbers/document codes/structure, and writes:
    - `hint_log.jsonl`
    - `retranslation_pairs_20.jsonl`
    - `retranslation_pairs_20.csv`
    - `run_summary.json`
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Callable

from legalner_zero.hymt2_demo import (
    build_glossary_index,
    compute_max_new_tokens,
    load_glossary,
    plan_demo_segments,
    validate_retranslation,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def read_demo_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def read_t22_meta(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sid = (row.get("segment_id") or "").strip()
            if sid:
                out[sid] = row
    return out


class HFHyMT2Translator:
    """Greedy FP16 HF translator matching VLSP HY A1 runtime settings."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "cuda",
        dtype_name: str = "float16",
        repetition_penalty: float = 1.05,
        expected_weights_sha256: str = "",
    ) -> None:
        self.model_dir = model_dir
        self.device = device
        self.dtype_name = dtype_name
        self.repetition_penalty = float(repetition_penalty)
        self.expected_weights_sha256 = expected_weights_sha256
        self.model = None
        self.tokenizer = None
        self.eos_ids: list[int] = []
        self.pad_id: int = 0
        self.info: dict = {}

    def load(self) -> dict:
        if self.model is not None:
            return self.info

        weights = self.model_dir / "model.safetensors"
        actual_sha = sha256_file(weights) if weights.exists() else ""
        if self.expected_weights_sha256 and actual_sha != self.expected_weights_sha256:
            raise ValueError(
                f"model.safetensors SHA-256 mismatch: got {actual_sha}, expected {self.expected_weights_sha256}"
            )

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.monotonic()
        dtype = getattr(torch, self.dtype_name)
        major = int(transformers.__version__.split(".")[0])
        kw = {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(str(self.model_dir), **kw).to(self.device)
        model.eval()

        raw_eos = getattr(model.generation_config, "eos_token_id", None)
        eos_set = set()
        if isinstance(raw_eos, (list, tuple)):
            eos_set.update(int(x) for x in raw_eos if x is not None)
        elif raw_eos is not None:
            eos_set.add(int(raw_eos))
        if tokenizer.eos_token_id is not None:
            eos_set.add(int(tokenizer.eos_token_id))
        self.eos_ids = sorted(eos_set)
        self.pad_id = (
            int(tokenizer.pad_token_id)
            if tokenizer.pad_token_id is not None
            else (self.eos_ids[0] if self.eos_ids else 0)
        )
        self.tokenizer = tokenizer
        self.model = model
        load_seconds = round(time.monotonic() - t0, 3)

        gpu_name = None
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            torch.cuda.reset_peak_memory_stats()

        self.info = {
            "model_dir": str(self.model_dir),
            "weights_sha256": actual_sha,
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
            "device": self.device,
            "gpu_name": gpu_name,
            "dtype": self.dtype_name,
            "repetition_penalty": self.repetition_penalty,
            "do_sample": False,
            "num_beams": 1,
            "eos_ids": self.eos_ids,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "load_seconds": load_seconds,
        }
        return self.info

    def translate_one(self, source_text: str, chat_prompt: str) -> dict:
        import torch

        self.load()
        src_tokens = len(self.tokenizer.encode(source_text, add_special_tokens=False))
        enc = self.tokenizer(chat_prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        prompt_tokens = int(enc["input_ids"].shape[1])
        max_new = compute_max_new_tokens(src_tokens, prompt_tokens)

        t0 = time.monotonic()
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                num_beams=1,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.pad_id,
                eos_token_id=self.eos_ids,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        secs = round(time.monotonic() - t0, 3)

        gen_ids = out[0, prompt_tokens:].tolist()
        eos_set = set(self.eos_ids)
        stop_idx = next((i for i, tok in enumerate(gen_ids) if tok in eos_set), None)
        if stop_idx is not None and stop_idx < max_new:
            eos = True
            trimmed = gen_ids[:stop_idx]
        else:
            eos = False
            trimmed = gen_ids[:max_new]
            while trimmed and trimmed[-1] == self.pad_id:
                trimmed.pop()
        text = self.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
        return {
            "text": text,
            "eos": eos,
            "source_tokens": src_tokens,
            "prompt_tokens": prompt_tokens,
            "output_tokens": len(trimmed) + (1 if eos else 0),
            "max_new_tokens": max_new,
            "seconds": secs,
        }


def execute_demo_pipeline(
    *,
    plans: list[dict],
    translate_fn: Callable[[str, str], dict] | None,
    dry_run: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """Execute at most 1 HY_TERMS re-translation per triggered segment and validate."""
    hint_logs: list[dict] = []
    pairs: list[dict] = []
    decision_counts: Counter[str] = Counter()
    group_decision_counts: dict[str, Counter[str]] = {}
    total_infer_seconds = 0.0
    total_attempts = 0

    for plan in plans:
        seg_id = plan["segment_id"]
        group = plan.get("t22_group") or "unknown"
        group_decision_counts.setdefault(group, Counter())

        candidate_en = ""
        final_en = plan["baseline_en"]
        retranslated = False
        attempts = 0
        gen_meta: dict | None = None
        validation: dict | None = None

        if not plan["should_retranslate"]:
            decision = (
                "skipped_no_hints"
                if plan["skip_reason"] == "no_valid_hints_after_filter"
                else "skipped_baseline_ok"
            )
        elif dry_run or translate_fn is None:
            decision = "planned_for_retranslation"
        else:
            # Strict T20 cap: at most 1 re-translation attempt per segment.
            attempts = 1
            total_attempts += 1
            retranslated = True
            gen_meta = translate_fn(plan["text"], plan["chat_prompt"])
            candidate_en = str(gen_meta.get("text") or "").strip()
            total_infer_seconds += float(gen_meta.get("seconds") or 0.0)
            validation = validate_retranslation(
                source_vi=plan["text"],
                baseline_en=plan["baseline_en"],
                candidate_en=candidate_en,
                accepted_hints=plan["accepted_hints"],
                unsatisfied_hints=plan["unsatisfied_hints"],
                eos=bool(gen_meta.get("eos", True)),
            )
            if validation["accepted"]:
                decision = "accepted_retranslation"
                final_en = candidate_en
            else:
                decision = "rejected_fallback"
                final_en = plan["baseline_en"]

        decision_counts[decision] += 1
        group_decision_counts[group][decision] += 1

        hint_logs.append(
            {
                "stt": plan["stt"],
                "segment_id": seg_id,
                "sample_id": plan["sample_id"],
                "domain": plan["domain"],
                "t22_group": plan["t22_group"],
                "t22_hy_mt2_nghi_sai": plan["t22_hy_mt2_nghi_sai"],
                "raw_pred_b_count": plan["raw_pred_b_count"],
                "span_decisions": plan["span_decisions"],
                "accepted_hints": plan["accepted_hints"],
                "unsatisfied_hints": plan["unsatisfied_hints"],
                "prompt_hints": plan["prompt_hints"],
                "should_retranslate": plan["should_retranslate"],
                "skip_reason": plan["skip_reason"],
                "attempts": attempts,
                "user_prompt": plan["user_prompt"],
                "generation": gen_meta,
                "validation": validation,
                "decision": decision,
            }
        )

        pairs.append(
            {
                "stt": plan["stt"],
                "segment_id": seg_id,
                "sample_id": plan["sample_id"],
                "domain": plan["domain"],
                "t22_group": plan["t22_group"],
                "t22_hy_mt2_nghi_sai": plan["t22_hy_mt2_nghi_sai"],
                "t22_note": plan["t22_note"],
                "text": plan["text"],
                "baseline_en": plan["baseline_en"],
                "candidate_en": candidate_en,
                "final_en": final_en,
                "changed": final_en != plan["baseline_en"],
                "retranslated": retranslated,
                "attempts": attempts,
                "decision": decision,
                "prompt_hints": [{"label": h["label"], "vi": h["vi"], "en": h["en"]} for h in plan["prompt_hints"]],
                "validation_failures": (validation or {}).get("failures", []),
                "fixed_hints": (validation or {}).get("fixed_hints", []),
                "inference_seconds": (gen_meta or {}).get("seconds"),
                "alignment_note": plan["alignment_note"],
            }
        )

    # Aggregate filter statistics across all 20 segments.
    raw_by_label: Counter[str] = Counter()
    accepted_by_label: Counter[str] = Counter()
    rejected_by_reason: Counter[str] = Counter()
    for log_row in hint_logs:
        for dec in log_row["span_decisions"]:
            raw_by_label[dec["label"]] += 1
            if dec["status"] == "accepted":
                accepted_by_label[dec["label"]] += 1
            else:
                rejected_by_reason[f"{dec['label']}:{dec['reason']}"] += 1

    summary = {
        "dry_run": dry_run,
        "total_segments": len(plans),
        "triggered_segments": sum(1 for p in plans if p["should_retranslate"]),
        "total_retranslation_attempts": total_attempts,
        "total_inference_seconds": round(total_infer_seconds, 3),
        "decisions": dict(sorted(decision_counts.items())),
        "decisions_by_t22_group": {
            grp: dict(sorted(cnt.items())) for grp, cnt in sorted(group_decision_counts.items())
        },
        "filter_stats": {
            "raw_pred_b_spans_by_label": dict(sorted(raw_by_label.items())),
            "accepted_spans_by_label": dict(sorted(accepted_by_label.items())),
            "rejected_spans_by_reason": dict(sorted(rejected_by_reason.items())),
        },
    }
    return hint_logs, pairs, summary


def write_demo_outputs(
    out_dir: Path,
    hint_logs: list[dict],
    pairs: list[dict],
    summary: dict,
) -> tuple[Path, Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hint_log_path = out_dir / "hint_log.jsonl"
    pairs_jsonl_path = out_dir / "retranslation_pairs_20.jsonl"
    pairs_csv_path = out_dir / "retranslation_pairs_20.csv"
    summary_path = out_dir / "run_summary.json"

    with hint_log_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in hint_logs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with pairs_jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_fields = [
        "stt",
        "segment_id",
        "domain",
        "t22_group",
        "t22_hy_mt2_nghi_sai",
        "decision",
        "changed",
        "prompt_hints",
        "validation_failures",
        "text",
        "baseline_en",
        "candidate_en",
        "final_en",
        "t22_note",
    ]
    with pairs_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in pairs:
            hints_str = " | ".join(f"{h['vi']} -> {h['en']}" for h in row["prompt_hints"])
            writer.writerow(
                {
                    "stt": row["stt"],
                    "segment_id": row["segment_id"],
                    "domain": row["domain"],
                    "t22_group": row["t22_group"],
                    "t22_hy_mt2_nghi_sai": row["t22_hy_mt2_nghi_sai"],
                    "decision": row["decision"],
                    "changed": row["changed"],
                    "prompt_hints": hints_str,
                    "validation_failures": "; ".join(row["validation_failures"]),
                    "text": row["text"],
                    "baseline_en": row["baseline_en"],
                    "candidate_en": row["candidate_en"],
                    "final_en": row["final_en"],
                    "t22_note": row["t22_note"],
                }
            )

    summary["output_hashes"] = {
        hint_log_path.name: sha256_file(hint_log_path),
        pairs_jsonl_path.name: sha256_file(pairs_jsonl_path),
        pairs_csv_path.name: sha256_file(pairs_csv_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return hint_log_path, pairs_jsonl_path, pairs_csv_path, summary_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("outputs/public_test_120_hymt2_baseline/public_test_120_hymt2_baseline.jsonl"),
    )
    parser.add_argument(
        "--demo-ids",
        type=Path,
        default=Path("data/annotations/t22_demo_hymt2/t22_demo_20_ids.txt"),
    )
    parser.add_argument(
        "--t22-csv",
        type=Path,
        default=Path("data/annotations/t22_demo_hymt2/t22_demo_20_ids.csv"),
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        default=Path("data/annotations/t22_demo_hymt2/t22_co_quan_glossary.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/hymt2_demo_20"),
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan and log hints without loading Hy-MT2")
    parser.add_argument("--model-dir", type=Path, default=None, help="Local directory containing merged HY-MT2 model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument(
        "--expected-weights-sha256",
        default="5dc305ae6c33c15a8440a4a8f9183e411004079eb737bc2da417b6a932dead81",
    )
    args = parser.parse_args(argv)

    if not args.dry_run and args.model_dir is None:
        parser.error("Provide --model-dir for inference, or pass --dry-run")

    baseline_rows = read_jsonl(args.baseline)
    baseline_by_id = {row["segment_id"]: row for row in baseline_rows}
    demo_ids = read_demo_ids(args.demo_ids)
    t22_meta = read_t22_meta(args.t22_csv)
    glossary_entries = load_glossary(args.glossary)
    glossary_index = build_glossary_index(glossary_entries)

    plans = plan_demo_segments(
        demo_ids=demo_ids,
        baseline_by_id=baseline_by_id,
        glossary_index=glossary_index,
        t22_meta_by_id=t22_meta,
    )

    model_info: dict | None = None
    translate_fn = None
    if not args.dry_run:
        translator = HFHyMT2Translator(
            args.model_dir,
            device=args.device,
            dtype_name=args.dtype,
            repetition_penalty=args.repetition_penalty,
            expected_weights_sha256=args.expected_weights_sha256,
        )
        model_info = translator.load()
        translate_fn = translator.translate_one

    hint_logs, pairs, summary = execute_demo_pipeline(
        plans=plans,
        translate_fn=translate_fn,
        dry_run=args.dry_run,
    )
    summary["input_hashes"] = {
        args.baseline.name: sha256_file(args.baseline),
        args.demo_ids.name: sha256_file(args.demo_ids),
        args.glossary.name: sha256_file(args.glossary),
    }
    if args.t22_csv is not None and args.t22_csv.exists():
        summary["input_hashes"][args.t22_csv.name] = sha256_file(args.t22_csv)
    if model_info is not None:
        summary["model"] = model_info

    hint_p, jsonl_p, csv_p, sum_p = write_demo_outputs(args.out_dir, hint_logs, pairs, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Outputs written to: {args.out_dir} ({hint_p.name}, {jsonl_p.name}, {csv_p.name}, {sum_p.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
