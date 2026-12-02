"""Run Tier 1 (Entity-Aware Unit-level MBR + upgraded post-check on 20 T22 segments)
and Tier 2 (7-kind layout parser + 1,600-token chunked VI->EN translation + Tier 2+1
combined MBR on the 5 Bat_dong_san public test documents).

Completely isolated from the locked T24/T25 deliverables.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from math import ceil
from pathlib import Path
import time
from typing import Callable

from legalner_zero.hymt2_demo import (
    build_glossary_index,
    build_hy_terms_prompt,
    compute_max_new_tokens,
    filter_entities_for_hints,
    load_glossary,
    normalize_vi_key,
    plan_demo_segments,
)
from legalner_zero.mt_mbr_chunk import (
    build_hy_default_prompt,
    extract_translation_units,
    is_hint_satisfied_v2,
    pack_chunks,
    parse_layout_v2,
    rebuild_document,
    select_entity_aware_mbr,
    sentence_chrf,
    split_overlong_unit,
    validate_retranslation_v2,
)


EXPECTED_A1_SHA256 = "5dc305ae6c33c15a8440a4a8f9183e411004079eb737bc2da417b6a932dead81"
DEFAULT_TIER2_SAMPLES = (
    "Bat_dong_san/73",
    "Bat_dong_san/137",
    "Bat_dong_san/93",
    "Bat_dong_san/155",
    "Bat_dong_san/143",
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


def read_lines(path: Path) -> list[str]:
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


class HFHyMT2MBRTranslator:
    """HF transformers FP16 translator supporting greedy, batched MBR sampling, and chunked passes."""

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
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = self.pad_id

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
            "eos_ids": self.eos_ids,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "load_seconds": load_seconds,
        }
        return self.info

    def token_len(self, text: str) -> int:
        self.load()
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _decode_generated(self, gen_ids: list[int], max_new: int) -> tuple[str, bool, int]:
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
        return text, eos, len(trimmed) + (1 if eos else 0)

    def generate_pool(
        self,
        source_text: str,
        chat_prompt: str,
        *,
        num_samples: int = 8,
        temperature: float = 0.7,
        top_p: float = 0.6,
        top_k: int = 20,
        base_seed: int = 101,
        seq_limit: int = 4096,
    ) -> tuple[list[dict], dict]:
        """Generate 1 greedy + `num_samples` stochastic candidates (batched for speed on GPU)."""
        import torch

        self.load()
        src_tokens = self.token_len(source_text)
        enc = self.tokenizer(chat_prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        prompt_tokens = int(enc["input_ids"].shape[1])
        max_new = compute_max_new_tokens(src_tokens, prompt_tokens, seq_limit=seq_limit)

        candidates: list[dict] = []
        t0 = time.monotonic()

        # 1. Greedy candidate (index 0).
        with torch.inference_mode():
            out_g = self.model.generate(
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
        g_text, g_eos, g_toks = self._decode_generated(out_g[0, prompt_tokens:].tolist(), max_new)
        candidates.append(
            {
                "mode": "greedy",
                "seed": None,
                "text": g_text,
                "eos": g_eos,
                "output_tokens": g_toks,
            }
        )

        # 2. Batched stochastic samples matching VLSP winner sampling settings (T=0.7, top_p=0.6, top_k=20).
        if num_samples > 0:
            torch.manual_seed(base_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(base_seed)
            with torch.inference_mode():
                out_s = self.model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    num_return_sequences=num_samples,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=self.repetition_penalty,
                    pad_token_id=self.pad_id,
                    eos_token_id=self.eos_ids,
                )
            for s_idx in range(num_samples):
                s_text, s_eos, s_toks = self._decode_generated(
                    out_s[s_idx, prompt_tokens:].tolist(), max_new
                )
                candidates.append(
                    {
                        "mode": f"sample_{s_idx + 1}",
                        "seed": base_seed + s_idx,
                        "text": s_text,
                        "eos": s_eos,
                        "output_tokens": s_toks,
                    }
                )

        secs = round(time.monotonic() - t0, 3)
        meta = {
            "source_tokens": src_tokens,
            "prompt_tokens": prompt_tokens,
            "max_new_tokens": max_new,
            "pool_size": len(candidates),
            "seconds": secs,
        }
        return candidates, meta

    def translate_greedy_batch(
        self,
        items: list[tuple[str, str]],
        *,
        batch_size: int = 8,
        seq_limit: int = 8192,
    ) -> list[dict]:
        """Translate a list of `(source_text, chat_prompt)` pairs with greedy FP16 batching."""
        import torch

        self.load()
        results: list[dict] = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            prompts = [p for _, p in batch]
            src_toks_list = [self.token_len(s) for s, _ in batch]
            enc = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(self.device)
            padded_prompt_len = int(enc["input_ids"].shape[1])
            max_src = max(src_toks_list)
            headroom = max(128, seq_limit - padded_prompt_len - 32)
            max_new = min(headroom, min(4096, max(256, ceil(2.2 * max_src) + 128)))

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
            per_item_secs = round(secs / len(batch), 3)
            for idx, (src_t, _) in enumerate(batch):
                text, eos, out_toks = self._decode_generated(
                    out[idx, padded_prompt_len:].tolist(), max_new
                )
                results.append(
                    {
                        "text": text,
                        "eos": eos,
                        "source_tokens": src_toks_list[idx],
                        "output_tokens": out_toks,
                        "max_new_tokens": max_new,
                        "seconds": per_item_secs,
                    }
                )
        return results


# ---------------------------------------------------------------------------
# Experiment 1: Tier 1A (Upgraded Post-Check) + Tier 1B (Entity-Aware MBR)
# ---------------------------------------------------------------------------


def run_tier1_experiment(
    *,
    plans: list[dict],
    pool_fn: Callable[[str, str, int], tuple[list[dict], dict]] | None,
    dry_run: bool = False,
    num_samples: int = 8,
    lambda_fix: float = 15.0,
    lambda_base: float = 0.15,
) -> tuple[list[dict], list[dict], dict]:
    """Run Tier 1A + Tier 1B on the 20 T22 demo segments."""
    cand_logs: list[dict] = []
    pairs: list[dict] = []
    t1a_counts: Counter[str] = Counter()
    t1b_counts: Counter[str] = Counter()
    total_infer_secs = 0.0

    for plan in plans:
        seg_id = plan["segment_id"]
        if not plan["should_retranslate"]:
            dec = (
                "skipped_no_hints"
                if plan["skip_reason"] == "no_valid_hints_after_filter"
                else "skipped_baseline_ok"
            )
            t1a_counts[dec] += 1
            t1b_counts[dec] += 1
            pairs.append(
                {
                    "stt": plan["stt"],
                    "segment_id": seg_id,
                    "domain": plan["domain"],
                    "t22_group": plan["t22_group"],
                    "text": plan["text"],
                    "baseline_en": plan["baseline_en"],
                    "tier1a_decision": dec,
                    "tier1a_en": plan["baseline_en"],
                    "tier1b_decision": dec,
                    "tier1b_mode": "baseline",
                    "tier1b_en": plan["baseline_en"],
                    "tier1b_valid_count": 0,
                    "tier1b_mbr_chrf": None,
                    "tier1a_failures": [],
                    "prompt_hints": [
                        {"label": h["label"], "vi": h["vi"], "en": h["en"]}
                        for h in plan["prompt_hints"]
                    ],
                }
            )
            continue

        if dry_run or pool_fn is None:
            t1a_counts["planned"] += 1
            t1b_counts["planned"] += 1
            pairs.append(
                {
                    "stt": plan["stt"],
                    "segment_id": seg_id,
                    "domain": plan["domain"],
                    "t22_group": plan["t22_group"],
                    "text": plan["text"],
                    "baseline_en": plan["baseline_en"],
                    "tier1a_decision": "planned",
                    "tier1a_en": plan["baseline_en"],
                    "tier1b_decision": "planned",
                    "tier1b_mode": "planned",
                    "tier1b_en": plan["baseline_en"],
                    "tier1b_valid_count": 0,
                    "tier1b_mbr_chrf": None,
                    "tier1a_failures": [],
                    "prompt_hints": [
                        {"label": h["label"], "vi": h["vi"], "en": h["en"]}
                        for h in plan["prompt_hints"]
                    ],
                }
            )
            continue

        seed = 100 + int(plan["stt"]) * 10
        candidates, gen_meta = pool_fn(plan["text"], plan["chat_prompt"], seed)
        total_infer_secs += float(gen_meta.get("seconds") or 0.0)

        # Tier 1A: greedy candidate (index 0) + upgraded validate_retranslation_v2.
        greedy_cand = candidates[0]
        val_1a = validate_retranslation_v2(
            source_vi=plan["text"],
            baseline_en=plan["baseline_en"],
            candidate_en=greedy_cand["text"],
            accepted_hints=plan["accepted_hints"],
            unsatisfied_hints=plan["unsatisfied_hints"],
            eos=bool(greedy_cand.get("eos", True)),
        )
        if val_1a["accepted"]:
            t1a_dec = "accepted_v2_greedy"
            t1a_en = greedy_cand["text"]
        else:
            t1a_dec = "rejected_fallback"
            t1a_en = plan["baseline_en"]

        # Tier 1B: Entity-Aware Unit-level MBR over the full 1+num_samples pool.
        mbr_res = select_entity_aware_mbr(
            source_vi=plan["text"],
            baseline_en=plan["baseline_en"],
            candidates=candidates,
            accepted_hints=plan["accepted_hints"],
            unsatisfied_hints=plan["unsatisfied_hints"],
            lambda_fix=lambda_fix,
            lambda_base=lambda_base,
        )

        t1a_counts[t1a_dec] += 1
        t1b_counts[mbr_res["decision"]] += 1

        cand_logs.append(
            {
                "stt": plan["stt"],
                "segment_id": seg_id,
                "t22_group": plan["t22_group"],
                "prompt_hints": plan["prompt_hints"],
                "gen_meta": gen_meta,
                "tier1a": {"decision": t1a_dec, "validation": val_1a},
                "tier1b": mbr_res,
            }
        )
        pairs.append(
            {
                "stt": plan["stt"],
                "segment_id": seg_id,
                "domain": plan["domain"],
                "t22_group": plan["t22_group"],
                "text": plan["text"],
                "baseline_en": plan["baseline_en"],
                "tier1a_decision": t1a_dec,
                "tier1a_en": t1a_en,
                "tier1b_decision": mbr_res["decision"],
                "tier1b_mode": mbr_res["selected_mode"],
                "tier1b_en": mbr_res["final_en"],
                "tier1b_valid_count": mbr_res["valid_count"],
                "tier1b_mbr_chrf": mbr_res["selected_mbr_chrf"],
                "tier1a_failures": val_1a["failures"],
                "prompt_hints": [
                    {"label": h["label"], "vi": h["vi"], "en": h["en"]}
                    for h in plan["prompt_hints"]
                ],
            }
        )

    summary = {
        "dry_run": dry_run,
        "total_segments": len(plans),
        "triggered_segments": sum(1 for p in plans if p["should_retranslate"]),
        "pool_size_per_triggered": 1 + num_samples,
        "lambda_fix": lambda_fix,
        "lambda_base": lambda_base,
        "tier1a_decisions": dict(sorted(t1a_counts.items())),
        "tier1b_decisions": dict(sorted(t1b_counts.items())),
        "tier1b_selected_non_greedy": sum(
            1
            for p in pairs
            if p["tier1b_decision"] == "accepted_mbr" and p["tier1b_mode"] != "greedy"
        ),
        "total_inference_seconds": round(total_infer_secs, 3),
    }
    return cand_logs, pairs, summary


# ---------------------------------------------------------------------------
# Experiment 2: Tier 2 (Layout v2 + Chunked 1,600t) + Tier 2+1 Combined MBR
# ---------------------------------------------------------------------------


def _score_documents(hyps: list[str], refs: list[str]) -> dict:
    """Compute corpus BLEU-13a, chrF, chrF++ (via sacrebleu if available) + mean pure-Python chrF."""
    py_chrf = round(
        sum(sentence_chrf(h, r) for h, r in zip(hyps, refs)) / max(1, len(hyps)), 3
    )
    out: dict = {"py_mean_doc_chrf": py_chrf}
    try:
        from sacrebleu.metrics import BLEU, CHRF

        bleu = BLEU(tokenize="13a")
        chrf = CHRF()
        chrf_pp = CHRF(word_order=2)
        out["sacrebleu_bleu"] = round(bleu.corpus_score(hyps, [refs]).score, 3)
        out["sacrebleu_chrf"] = round(chrf.corpus_score(hyps, [refs]).score, 3)
        out["sacrebleu_chrf_pp"] = round(chrf_pp.corpus_score(hyps, [refs]).score, 3)
    except Exception as exc:
        out["sacrebleu_error"] = repr(exc)
    return out


def run_tier2_experiment(
    *,
    docs: list[dict],
    hints_by_sample_id: dict[str, list[dict]],
    translator: HFHyMT2MBRTranslator | None,
    dry_run: bool = False,
    chunk_budget: int = 1600,
    mbr_samples: int = 4,
    fallback_batch_size: int = 8,
) -> tuple[dict[str, dict], dict]:
    """Run Tier 2 layout-aware chunked translation + Tier 2+1 MBR refinement on full documents.

    Each item in `docs` has keys: `sample_id`, `domain`, `vietnamese_markdown`,
    `english_markdown`, and optional `baseline_md`.
    """
    token_len_fn = translator.token_len if (translator is not None and not dry_run) else None
    per_doc_results: dict[str, dict] = {}

    refs_all: list[str] = []
    base_all: list[str] = []
    t2_all: list[str] = []
    t21_all: list[str] = []

    total_chunks = 0
    total_fallback_chunks = 0
    total_units = 0
    total_fallback_units = 0
    total_t2_secs = 0.0
    total_t21_mbr_secs = 0.0
    total_t21_refined = 0

    for doc in docs:
        sample_id = doc["sample_id"]
        vi_md = doc["vietnamese_markdown"]
        ref_md = doc["english_markdown"]
        base_md = doc.get("baseline_md") or ""

        blocks = parse_layout_v2(vi_md)
        units = extract_translation_units(blocks)
        chunks = pack_chunks(units, budget_tokens=chunk_budget, token_len_fn=token_len_fn)
        kind_counts = Counter(b.kind for b in blocks)

        total_chunks += len(chunks)
        total_units += len(units)

        if dry_run or translator is None:
            per_doc_results[sample_id] = {
                "sample_id": sample_id,
                "vi_chars": len(vi_md),
                "block_count": len(blocks),
                "block_kinds": dict(sorted(kind_counts.items())),
                "unit_count": len(units),
                "chunk_count": len(chunks),
                "dry_run": True,
            }
            continue

        # 1. Translate each chunk with 1 unit per line; fallback to batched unit-by-unit if lines mismatch.
        translated_by_uid: dict[int, str] = {}
        doc_fallback_chunks = 0
        doc_fallback_units = 0
        doc_t2_secs = 0.0

        for ch_idx, chunk in enumerate(chunks):
            if len(chunk) == 1 and translator.token_len(chunk[0].text) > chunk_budget:
                pieces = split_overlong_unit(chunk[0].text, chunk_budget, translator.token_len)
                items = [(p, build_hy_default_prompt(p)[1]) for p in pieces]
                piece_res = translator.translate_greedy_batch(items, batch_size=fallback_batch_size)
                doc_t2_secs += sum(r["seconds"] for r in piece_res)
                translated_by_uid[chunk[0].unit_id] = " ".join(r["text"].strip() for r in piece_res)
                continue

            chunk_src = "\n".join(u.text for u in chunk)
            _, chat_prompt = build_hy_default_prompt(chunk_src)
            res = translator.translate_greedy_batch([(chunk_src, chat_prompt)], batch_size=1)[0]
            doc_t2_secs += float(res["seconds"])

            out_lines = [ln.strip() for ln in res["text"].splitlines() if ln.strip()]
            if res["eos"] and len(out_lines) == len(chunk):
                for u, out_ln in zip(chunk, out_lines):
                    translated_by_uid[u.unit_id] = out_ln
            else:
                # Paper Section 4.1 fallback: translate chunk units individually in a batched pass.
                doc_fallback_chunks += 1
                doc_fallback_units += len(chunk)
                fb_items = [(u.text, build_hy_default_prompt(u.text)[1]) for u in chunk]
                fb_res = translator.translate_greedy_batch(fb_items, batch_size=fallback_batch_size)
                doc_t2_secs += sum(r["seconds"] for r in fb_res)
                for u, r in zip(chunk, fb_res):
                    translated_by_uid[u.unit_id] = r["text"].strip()

        t2_md = rebuild_document(blocks, units, translated_by_uid)
        total_fallback_chunks += doc_fallback_chunks
        total_fallback_units += doc_fallback_units
        total_t2_secs += doc_t2_secs

        # 2. Tier 2 + Tier 1 combined: refine units matching sample's NER B hints via Entity-Aware MBR.
        refined_by_uid = dict(translated_by_uid)
        sample_hint_records = hints_by_sample_id.get(sample_id, [])
        doc_mbr_secs = 0.0
        doc_refined_logs: list[dict] = []

        for u in units:
            u_norm = normalize_vi_key(u.text)
            matched_hints: list[dict] = []
            seen_h: set[tuple[str, str]] = set()
            for rec in sample_hint_records:
                for h in rec["accepted_hints"]:
                    h_vi_norm = normalize_vi_key(h["vi"])
                    if h_vi_norm and h_vi_norm in u_norm:
                        key = (h["vi"], h["en"])
                        if key not in seen_h:
                            seen_h.add(key)
                            matched_hints.append(h)
            if not matched_hints:
                continue

            cur_en = translated_by_uid[u.unit_id]
            unsat = [h for h in matched_hints if not is_hint_satisfied_v2(h, cur_en)]
            if not unsat:
                continue

            prompt_hints = list(unsat)
            seen_p = {(h["vi"], h["en"]) for h in prompt_hints}
            for h in matched_hints:
                if h["label"] == "VAN_BAN" and (h["vi"], h["en"]) not in seen_p:
                    seen_p.add((h["vi"], h["en"]))
                    prompt_hints.append(h)

            _, hy_prompt = build_hy_terms_prompt(u.text, prompt_hints)
            cands, gmeta = translator.generate_pool(
                u.text,
                hy_prompt,
                num_samples=mbr_samples,
                base_seed=500 + u.unit_id,
            )
            doc_mbr_secs += float(gmeta["seconds"])
            mbr_out = select_entity_aware_mbr(
                source_vi=u.text,
                baseline_en=cur_en,
                candidates=cands,
                accepted_hints=matched_hints,
                unsatisfied_hints=unsat,
            )
            if mbr_out["decision"] == "accepted_mbr":
                refined_by_uid[u.unit_id] = mbr_out["final_en"]
                total_t21_refined += 1
            doc_refined_logs.append(
                {
                    "unit_id": u.unit_id,
                    "kind": u.kind,
                    "decision": mbr_out["decision"],
                    "selected_mode": mbr_out["selected_mode"],
                    "unsatisfied_hints": [{"vi": h["vi"], "en": h["en"]} for h in unsat],
                    "before_en": cur_en,
                    "after_en": refined_by_uid[u.unit_id],
                }
            )

        t21_md = rebuild_document(blocks, units, refined_by_uid)
        total_t21_mbr_secs += doc_mbr_secs

        refs_all.append(ref_md)
        t2_all.append(t2_md)
        t21_all.append(t21_md)
        if base_md:
            base_all.append(base_md)

        doc_scores = {
            "tier2_chunked": _score_documents([t2_md], [ref_md]),
            "tier2_plus_tier1_mbr": _score_documents([t21_md], [ref_md]),
        }
        if base_md:
            doc_scores["vlsp_a1_baseline"] = _score_documents([base_md], [ref_md])

        per_doc_results[sample_id] = {
            "sample_id": sample_id,
            "vi_chars": len(vi_md),
            "block_count": len(blocks),
            "block_kinds": dict(sorted(kind_counts.items())),
            "unit_count": len(units),
            "chunk_count": len(chunks),
            "fallback_chunks": doc_fallback_chunks,
            "fallback_units": doc_fallback_units,
            "fallback_unit_rate": round(doc_fallback_units / max(1, len(units)), 4),
            "tier2_seconds": round(doc_t2_secs, 3),
            "tier21_mbr_seconds": round(doc_mbr_secs, 3),
            "tier21_units_triggered": len(doc_refined_logs),
            "tier21_units_accepted": sum(
                1 for r in doc_refined_logs if r["decision"] == "accepted_mbr"
            ),
            "scores": doc_scores,
            "tier21_refinements": doc_refined_logs,
            "tier2_md": t2_md,
            "tier21_md": t21_md,
        }

    corpus_scores: dict = {}
    if not dry_run and refs_all:
        if len(base_all) == len(refs_all):
            corpus_scores["vlsp_a1_baseline"] = _score_documents(base_all, refs_all)
        corpus_scores["tier2_chunked"] = _score_documents(t2_all, refs_all)
        corpus_scores["tier2_plus_tier1_mbr"] = _score_documents(t21_all, refs_all)

    summary = {
        "dry_run": dry_run,
        "documents": [d["sample_id"] for d in docs],
        "chunk_budget_tokens": chunk_budget,
        "mbr_samples_per_refined_unit": mbr_samples,
        "total_units": total_units,
        "total_chunks": total_chunks,
        "total_fallback_chunks": total_fallback_chunks,
        "total_fallback_units": total_fallback_units,
        "fallback_unit_rate": round(total_fallback_units / max(1, total_units), 4),
        "tier2_inference_seconds": round(total_t2_secs, 3),
        "tier21_mbr_seconds": round(total_t21_mbr_secs, 3),
        "tier21_units_accepted": total_t21_refined,
        "corpus_scores": corpus_scores,
    }
    return per_doc_results, summary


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
        "--tier2-docs",
        type=Path,
        default=None,
        help="JSONL of full public test docs (sample_id, domain, vietnamese_markdown, english_markdown, baseline_md)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ext_mt_mbr_chunk"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--tier1-samples", type=int, default=8)
    parser.add_argument("--tier2-chunk-budget", type=int, default=1600)
    parser.add_argument("--tier2-mbr-samples", type=int, default=4)
    parser.add_argument("--expected-weights-sha256", default=EXPECTED_A1_SHA256)
    args = parser.parse_args(argv)

    if not args.dry_run and args.model_dir is None:
        parser.error("Provide --model-dir for inference, or pass --dry-run")

    baseline_rows = read_jsonl(args.baseline)
    baseline_by_id = {r["segment_id"]: r for r in baseline_rows}
    demo_ids = read_lines(args.demo_ids)
    t22_meta = read_t22_meta(args.t22_csv)
    glossary_entries = load_glossary(args.glossary)
    glossary_index = build_glossary_index(glossary_entries)

    plans = plan_demo_segments(
        demo_ids=demo_ids,
        baseline_by_id=baseline_by_id,
        glossary_index=glossary_index,
        t22_meta_by_id=t22_meta,
    )

    translator: HFHyMT2MBRTranslator | None = None
    model_info: dict | None = None
    if not args.dry_run:
        translator = HFHyMT2MBRTranslator(
            args.model_dir,
            device=args.device,
            dtype_name=args.dtype,
            repetition_penalty=args.repetition_penalty,
            expected_weights_sha256=args.expected_weights_sha256,
        )
        model_info = translator.load()

    def _pool_fn(src_text: str, chat_prompt: str, seed: int) -> tuple[list[dict], dict]:
        assert translator is not None
        return translator.generate_pool(
            src_text,
            chat_prompt,
            num_samples=args.tier1_samples,
            base_seed=seed,
        )

    t1_logs, t1_pairs, t1_summary = run_tier1_experiment(
        plans=plans,
        pool_fn=None if args.dry_run else _pool_fn,
        dry_run=args.dry_run,
        num_samples=args.tier1_samples,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "tier1_candidates_log.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in t1_logs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out_dir / "tier1_mbr_20.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in t1_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_fields = [
        "stt",
        "segment_id",
        "domain",
        "t22_group",
        "tier1a_decision",
        "tier1b_decision",
        "tier1b_mode",
        "tier1b_valid_count",
        "tier1b_mbr_chrf",
        "tier1a_failures",
        "text",
        "baseline_en",
        "tier1a_en",
        "tier1b_en",
    ]
    with (args.out_dir / "tier1_mbr_20.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in t1_pairs:
            writer.writerow(
                {
                    **{k: r[k] for k in csv_fields if k != "tier1a_failures"},
                    "tier1a_failures": "; ".join(r["tier1a_failures"]),
                }
            )

    t2_summary: dict | None = None
    if args.tier2_docs is not None and args.tier2_docs.exists():
        docs = read_jsonl(args.tier2_docs)
        # Collect filtered NER B hints across all 120 baseline rows grouped by sample_id.
        hints_by_sample: dict[str, list[dict]] = {}
        for row in baseline_rows:
            acc, _ = filter_entities_for_hints(
                domain=row["domain"],
                source_text=row["text"],
                pred_b_entities=row.get("pred_b_entities") or [],
                glossary_index=glossary_index,
            )
            if acc:
                hints_by_sample.setdefault(row["sample_id"], []).append(
                    {"segment_id": row["segment_id"], "accepted_hints": acc}
                )

        per_doc, t2_summary = run_tier2_experiment(
            docs=docs,
            hints_by_sample_id=hints_by_sample,
            translator=translator,
            dry_run=args.dry_run,
            chunk_budget=args.tier2_chunk_budget,
            mbr_samples=args.tier2_mbr_samples,
        )

        t2_dir = args.out_dir / "tier2_docs"
        t2_dir.mkdir(parents=True, exist_ok=True)
        meta_per_doc: dict[str, dict] = {}
        for sid, info in per_doc.items():
            safe_name = sid.replace("/", "__")
            if "tier2_md" in info:
                (t2_dir / f"{safe_name}.tier2.md").write_text(info["tier2_md"], encoding="utf-8")
            if "tier21_md" in info:
                (t2_dir / f"{safe_name}.tier21_mbr.md").write_text(info["tier21_md"], encoding="utf-8")
            meta_per_doc[sid] = {k: v for k, v in info.items() if k not in ("tier2_md", "tier21_md")}

        (args.out_dir / "tier2_doc_report.json").write_text(
            json.dumps(meta_per_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    summary = {
        "model": model_info,
        "tier1": t1_summary,
        "tier2": t2_summary,
    }
    (args.out_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
