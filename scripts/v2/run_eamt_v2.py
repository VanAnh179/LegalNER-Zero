"""Run Stage 3 v2 inference-time Entity-Aware MT (MT-1..MT-4) on frozen HY-MT2-1.8B A1.

Supports:
- MT-1: v1 Otter B + 24 static glossary + Greedy + Cổng v1
- MT-2: NER v2 + Glossary 365 + Greedy + Cổng v2
- MT-3: MT-2 + selective Entity-Aware MBR 1x9 + Cổng v2
- MT-4: MT-3 + Document Entity Table & Document-Consistent MBR 1x9 + Cổng v2

Outputs eval_eamt-compatible hypothesis JSONL files, auditable gate/trigger logs,
runtime summary JSON, and SHA256SUMS.txt. Supports full CPU `--dry-run`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
import time

from legalner_zero.hymt2_demo import (
    build_glossary_index,
    compute_max_new_tokens,
    load_glossary,
)
from legalner_zero.v2.eamt_pipeline import (
    DocumentEntityMemory,
    EAMT_CONFIGS,
    apply_gate_and_select,
    build_hy_default_prompt,
    load_v2_glossary,
    plan_segment_for_config,
)
from legalner_zero.v2.locked_eval import read_jsonl, sha256_file, write_jsonl, write_sha256sums

EXPECTED_A1_SHA256 = "5dc305ae6c33c15a8440a4a8f9183e411004079eb737bc2da417b6a932dead81"

CONFIG_SLUG = {
    "MT-1": "mt1_v1_greedy",
    "MT-2": "mt2_v2_greedy",
    "MT-3": "mt3_v2_mbr",
    "MT-4": "mt4_v2_doc_mbr",
}


class HFHyMT2EAMTTranslator:
    """Frozen HY-MT2-1.8B A1 FP16 translator with greedy batching and selective 1x9 MBR pools."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "cuda",
        dtype_name: str = "float16",
        repetition_penalty: float = 1.05,
        expected_weights_sha256: str = EXPECTED_A1_SHA256,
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
        eos_set: set[int] = set()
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
            _init = torch.empty(1, device=self.device)
            del _init
            torch.cuda.synchronize()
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

    def translate_greedy_batch(
        self,
        items: list[tuple[str, str]],
        *,
        batch_size: int = 8,
        seq_limit: int = 4096,
    ) -> list[dict]:
        """Translate `(source_text, chat_prompt)` pairs with greedy FP16 batching + OOM split."""
        import torch

        self.load()
        results: list[dict] = []

        def _run_chunk(chunk: list[tuple[str, str]]) -> list[dict]:
            prompts = [p for _, p in chunk]
            src_toks_list = [self.token_len(s) for s, _ in chunk]
            enc = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(self.device)
            padded_prompt_len = int(enc["input_ids"].shape[1])
            max_src = max(src_toks_list)
            headroom = max(64, seq_limit - padded_prompt_len - 32)
            max_new = min(headroom, max(256, ceil(2.5 * max_src) + 128))
            t0 = time.monotonic()
            try:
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
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                mid = max(1, len(chunk) // 2)
                return _run_chunk(chunk[:mid]) + _run_chunk(chunk[mid:])

            secs = round(time.monotonic() - t0, 3)
            per_item_secs = round(secs / len(chunk), 3)
            out_rows: list[dict] = []
            for idx in range(len(chunk)):
                text, eos, out_toks = self._decode_generated(
                    out[idx, padded_prompt_len:].tolist(), max_new
                )
                out_rows.append(
                    {
                        "text": text,
                        "eos": eos,
                        "source_tokens": src_toks_list[idx],
                        "output_tokens": out_toks,
                        "max_new_tokens": max_new,
                        "seconds": per_item_secs,
                    }
                )
            return out_rows

        for start in range(0, len(items), batch_size):
            results.extend(_run_chunk(items[start : start + batch_size]))
        return results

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
        """Generate 1 greedy + `num_samples` stochastic candidates (batched, with OOM split fallback)."""
        import torch

        self.load()
        src_tokens = self.token_len(source_text)
        enc = self.tokenizer(chat_prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        prompt_tokens = int(enc["input_ids"].shape[1])
        max_new = compute_max_new_tokens(src_tokens, prompt_tokens, seq_limit=seq_limit)

        candidates: list[dict] = []
        t0 = time.monotonic()

        # Candidate 0: Greedy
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

        # Stochastic samples (1..num_samples) matching VLSP settings (T=0.7, top_p=0.6, top_k=20)
        if num_samples > 0:
            def _gen_samples(count: int, seed_offset: int) -> list[dict]:
                torch.manual_seed(base_seed + seed_offset)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(base_seed + seed_offset)
                try:
                    with torch.inference_mode():
                        out_s = self.model.generate(
                            **enc,
                            max_new_tokens=max_new,
                            do_sample=True,
                            num_return_sequences=count,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=self.repetition_penalty,
                            pad_token_id=self.pad_id,
                            eos_token_id=self.eos_ids,
                        )
                    out_list = []
                    for s_i in range(count):
                        s_text, s_eos, s_toks = self._decode_generated(
                            out_s[s_i, prompt_tokens:].tolist(), max_new
                        )
                        out_list.append(
                            {
                                "mode": f"sample_{seed_offset + s_i + 1}",
                                "seed": base_seed + seed_offset + s_i,
                                "text": s_text,
                                "eos": s_eos,
                                "output_tokens": s_toks,
                            }
                        )
                    return out_list
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if count == 1:
                        raise
                    mid = max(1, count // 2)
                    return _gen_samples(mid, seed_offset) + _gen_samples(count - mid, seed_offset + mid)

            candidates.extend(_gen_samples(num_samples, 0))

        secs = round(time.monotonic() - t0, 3)
        meta = {
            "source_tokens": src_tokens,
            "prompt_tokens": prompt_tokens,
            "max_new_tokens": max_new,
            "pool_size": len(candidates),
            "seconds": secs,
        }
        return candidates, meta


def _deterministic_seed(segment_id: str, base_seed: int = 20261219) -> int:
    digest = hashlib.sha256(segment_id.encode("utf-8")).hexdigest()[:8]
    return (base_seed + int(digest, 16)) % (2**31 - 1000)


def _mock_generate_pool(plan: dict, num_samples: int) -> tuple[list[dict], dict]:
    """Deterministic CPU dry-run candidate generator injecting target hints into baseline."""
    base = plan["baseline_en"].strip() or f"[DRYRUN_EN] {plan['text']}"
    hint_tail = "; ".join(h["en"] for h in plan["unsatisfied_hints"])
    cand0_text = f"{base} ({hint_tail})" if hint_tail else base
    cands = [
        {"mode": "greedy", "seed": None, "text": cand0_text, "eos": True, "output_tokens": len(cand0_text.split())}
    ]
    for i in range(num_samples):
        txt = cand0_text if i % 2 == 0 else f"{base} - {hint_tail}" if hint_tail else base
        cands.append(
            {
                "mode": f"sample_{i + 1}",
                "seed": 101 + i,
                "text": txt,
                "eos": True,
                "output_tokens": len(txt.split()),
            }
        )
    return cands, {
        "source_tokens": max(1, len(plan["text"].split())),
        "prompt_tokens": max(1, len(plan["chat_prompt"].split())),
        "max_new_tokens": 256,
        "pool_size": len(cands),
        "seconds": 0.0,
        "dry_run": True,
    }


def _resolve_doc_id(row: dict) -> str:
    for field in ("doc_id", "sample_id", "procedure_id"):
        val = row.get(field)
        if val:
            return str(val)
    sid = str(row["segment_id"])
    return sid.split(":", 1)[0] if ":" in sid else sid


def run_eamt_suite(
    *,
    segments: list[dict],
    configs: list[str],
    v2_ner_by_id: dict[str, list[dict]],
    v1_ner_by_id: dict[str, list[dict]] | None,
    glossary_v1: dict | None,
    glossary_v2: dict | None,
    doc_memory: DocumentEntityMemory | None,
    translator: HFHyMT2EAMTTranslator | None,
    out_dir: Path,
    dry_run: bool = False,
    generate_missing_baseline: bool = False,
    baseline_batch_size: int = 8,
    mbr_samples: int = 8,
    mbr_temperature: float = 0.7,
    mbr_top_p: float = 0.6,
    mbr_top_k: int = 20,
    lambda_fix: float = 15.0,
    lambda_base: float = 0.15,
    lambda_doc: float = 10.0,
) -> dict:
    """Execute requested EA-MT configs (`MT-1..MT-4`) and persist all artifacts + SHA256SUMS.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_suite_start = time.monotonic()

    # Step 1: Ensure every segment has an MT-0 baseline translation.
    baseline_by_id: dict[str, str] = {}
    missing_indices: list[int] = []
    for idx, seg in enumerate(segments):
        sid = str(seg["segment_id"])
        base = seg.get("hy_mt2_en") or seg.get("baseline_en") or seg.get("hyp") or ""
        if str(base).strip():
            baseline_by_id[sid] = str(base).strip()
        else:
            missing_indices.append(idx)

    mt0_gen_seconds = 0.0
    if missing_indices:
        if not generate_missing_baseline:
            raise ValueError(
                f"{len(missing_indices)} segment(s) lack baseline translation; pass --generate-missing-baseline"
            )
        t0_base = time.monotonic()
        if dry_run:
            from legalner_zero.hymt2_demo import LEADING_LIST_MARKER_RE
            for idx in missing_indices:
                seg = segments[idx]
                m = LEADING_LIST_MARKER_RE.match(seg["text"])
                prefix = m.group(0) if m else ""
                baseline_by_id[str(seg["segment_id"])] = f"{prefix}[DRYRUN_MT0] {seg['text'][len(prefix):]}"
        else:
            assert translator is not None
            items = [(segments[i]["text"], build_hy_default_prompt(segments[i]["text"])[1]) for i in missing_indices]
            gen_rows = translator.translate_greedy_batch(items, batch_size=baseline_batch_size)
            for idx, gen in zip(missing_indices, gen_rows, strict=True):
                baseline_by_id[str(segments[idx]["segment_id"])] = gen["text"]
        mt0_gen_seconds = round(time.monotonic() - t0_base, 3)

    # Save MT-0 baseline JSONL (eval_eamt compatible)
    mt0_rows = []
    for seg in segments:
        sid = str(seg["segment_id"])
        doc_id = _resolve_doc_id(seg)
        mt0_rows.append(
            {
                "segment_id": sid,
                "doc_id": doc_id,
                "sample_id": doc_id,
                "domain": str(seg.get("domain") or ""),
                "src": seg["text"],
                "text": seg["text"],
                "hyp": baseline_by_id[sid],
                "baseline_en": baseline_by_id[sid],
                "config": "MT-0",
                "decision": "baseline",
                "triggered": False,
                "entities": v2_ner_by_id.get(sid, seg.get("entities") or []),
            }
        )
    write_jsonl(out_dir / "mt0_baseline.jsonl", mt0_rows)

    # Step 2: Plan all requested configs deterministically.
    plans_by_cfg: dict[str, list[dict]] = {}
    for cfg in configs:
        cfg_plans: list[dict] = []
        for seg in segments:
            sid = str(seg["segment_id"])
            doc_id = _resolve_doc_id(seg)
            domain = str(seg.get("domain") or "")
            v1_ents = (v1_ner_by_id or {}).get(sid, seg.get("pred_b_entities") or [])
            v2_ents = v2_ner_by_id.get(sid, seg.get("entities") or [])
            plan = plan_segment_for_config(
                config_name=cfg,
                segment_id=sid,
                doc_id=doc_id,
                domain=domain,
                source_text=seg["text"],
                baseline_en=baseline_by_id[sid],
                v1_entities=v1_ents,
                v2_entities=v2_ents,
                glossary_v1=glossary_v1,
                glossary_v2=glossary_v2,
                doc_memory=doc_memory,
            )
            cfg_plans.append(plan)
        plans_by_cfg[cfg] = cfg_plans

    # Determine required pool size per unique (segment_id, chat_prompt) so MT-2/MT-3/MT-4 share identical prompts!
    needed_samples_by_key: dict[tuple[str, str], int] = {}
    for cfg in configs:
        need = mbr_samples if cfg in ("MT-3", "MT-4") else 0
        for plan in plans_by_cfg[cfg]:
            if not plan["should_retranslate"]:
                continue
            key = (plan["segment_id"], plan["chat_prompt"])
            needed_samples_by_key[key] = max(needed_samples_by_key.get(key, 0), need)

    # Step 3: Execute generation once per unique triggered (segment_id, chat_prompt).
    pool_cache: dict[tuple[str, str], tuple[list[dict], dict]] = {}
    unique_gen_seconds = 0.0
    for cfg in configs:
        for plan in plans_by_cfg[cfg]:
            if not plan["should_retranslate"]:
                continue
            key = (plan["segment_id"], plan["chat_prompt"])
            if key in pool_cache:
                continue
            n_samp = needed_samples_by_key[key]
            if dry_run:
                cands, meta = _mock_generate_pool(plan, n_samp)
            else:
                assert translator is not None
                seed = _deterministic_seed(plan["segment_id"])
                cands, meta = translator.generate_pool(
                    plan["text"],
                    plan["chat_prompt"],
                    num_samples=n_samp,
                    temperature=mbr_temperature,
                    top_p=mbr_top_p,
                    top_k=mbr_top_k,
                    base_seed=seed,
                )
            unique_gen_seconds += float(meta.get("seconds", 0.0))
            pool_cache[key] = (cands, meta)

    # Step 4: Score, gate, select, and write hypothesis + audit log per config.
    config_summaries: dict[str, dict] = {}
    for cfg in configs:
        t_cfg = time.monotonic()
        slug = CONFIG_SLUG[cfg]
        hyp_rows: list[dict] = []
        log_rows: list[dict] = []
        decision_counts: Counter[str] = Counter()
        selected_mode_counts: Counter[str] = Counter()
        failure_counts: Counter[str] = Counter()
        triggered_count = 0
        reused_pool_count = 0
        cfg_gen_seconds = 0.0
        seen_keys_in_cfg: set[tuple[str, str]] = set()

        for seg, plan in zip(segments, plans_by_cfg[cfg], strict=True):
            sid = plan["segment_id"]
            doc_id = plan["doc_id"]
            if plan["should_retranslate"]:
                triggered_count += 1
                key = (sid, plan["chat_prompt"])
                full_cands, gen_meta = pool_cache[key]
                cands = full_cands[:1] if cfg in ("MT-1", "MT-2") else full_cands
                if key in seen_keys_in_cfg:
                    reused_pool_count += 1
                seen_keys_in_cfg.add(key)
                cfg_gen_seconds += float(gen_meta.get("seconds", 0.0))
            else:
                cands = []
                gen_meta = {"pool_size": 0, "seconds": 0.0}

            sel = apply_gate_and_select(
                plan=plan,
                candidates=cands,
                lambda_fix=lambda_fix,
                lambda_base=lambda_base,
                lambda_doc=lambda_doc,
            )
            decision_counts[sel["decision"]] += 1
            selected_mode_counts[sel["selected_mode"]] += 1
            for fail in sel.get("failures") or []:
                failure_counts[fail.split(":", 1)[0]] += 1

            hyp_rows.append(
                {
                    "segment_id": sid,
                    "doc_id": doc_id,
                    "sample_id": doc_id,
                    "domain": plan["domain"],
                    "src": plan["text"],
                    "text": plan["text"],
                    "hyp": sel["final_en"],
                    "baseline_en": plan["baseline_en"],
                    "config": cfg,
                    "decision": sel["decision"],
                    "triggered": plan["should_retranslate"],
                    "used_mbr": cfg in ("MT-3", "MT-4") and plan["should_retranslate"],
                    "selected_mode": sel["selected_mode"],
                    "valid_count": sel["valid_count"],
                    "fixed_hints": sel.get("fixed_hints") or [],
                    "failures": sel.get("failures") or [],
                    "entities": v2_ner_by_id.get(sid, seg.get("entities") or []),
                }
            )
            log_rows.append(
                {
                    "config": cfg,
                    "segment_id": sid,
                    "doc_id": doc_id,
                    "domain": plan["domain"],
                    "should_retranslate": plan["should_retranslate"],
                    "skip_reason": plan["skip_reason"],
                    "accepted_hints_count": len(plan["accepted_hints"]),
                    "unsatisfied_hints_count": len(plan["unsatisfied_hints"]),
                    "prompt_hints": [
                        {"label": h["label"], "vi": h["vi"], "en": h["en"], "doc_locked": bool(h.get("doc_locked"))}
                        for h in plan["prompt_hints"]
                    ],
                    "decision": sel["decision"],
                    "selected_index": sel["selected_index"],
                    "selected_mode": sel["selected_mode"],
                    "valid_count": sel["valid_count"],
                    "selected_utility": sel.get("selected_utility"),
                    "selected_mbr_chrf": sel.get("selected_mbr_chrf"),
                    "selected_doc_consistency_ratio": sel.get("selected_doc_consistency_ratio"),
                    "failures": sel.get("failures") or [],
                    "fixed_hints": sel.get("fixed_hints") or [],
                    "gen_meta": gen_meta,
                    "candidates": sel.get("candidates") or [],
                }
            )

        write_jsonl(out_dir / f"{slug}.jsonl", hyp_rows)
        write_jsonl(out_dir / f"{slug}_gate_log.jsonl", log_rows)

        accepted_n = sum(v for k, v in decision_counts.items() if k.startswith("accepted"))
        rejected_n = decision_counts.get("rejected_fallback", 0)
        config_summaries[cfg] = {
            "slug": slug,
            "segments": len(segments),
            "triggered": triggered_count,
            "trigger_rate": round(triggered_count / max(1, len(segments)), 4),
            "accepted": accepted_n,
            "rejected_fallback": rejected_n,
            "skipped": decision_counts.get("skipped", 0),
            "acceptance_rate_given_triggered": round(accepted_n / triggered_count, 4) if triggered_count else 0.0,
            "decision_counts": dict(decision_counts),
            "selected_mode_counts": dict(selected_mode_counts),
            "failure_counts": dict(failure_counts),
            "non_greedy_mbr_wins": sum(
                v for k, v in selected_mode_counts.items() if k.startswith("sample_")
            ),
            "gen_seconds_attributed": round(cfg_gen_seconds, 3),
            "postprocess_seconds": round(time.monotonic() - t_cfg, 3),
        }

    summary = {
        "dry_run": dry_run,
        "segments": len(segments),
        "configs_run": configs,
        "mbr_pool_size": 1 + mbr_samples,
        "mbr_params": {
            "temperature": mbr_temperature,
            "top_p": mbr_top_p,
            "top_k": mbr_top_k,
            "lambda_fix": lambda_fix,
            "lambda_base": lambda_base,
            "lambda_doc": lambda_doc,
        },
        "baseline_generated_count": len(missing_indices),
        "mt0_gen_seconds": mt0_gen_seconds,
        "unique_retranslation_prompts": len(pool_cache),
        "unique_retranslation_seconds": round(unique_gen_seconds, 3),
        "total_suite_seconds": round(time.monotonic() - t_suite_start, 3),
        "model": translator.info if translator is not None else None,
        "configs": config_summaries,
    }
    (out_dir / "eamt_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(out_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", required=True, type=Path, help="Input segments JSONL (with or without hy_mt2_en)")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--configs", nargs="+", default=list(EAMT_CONFIGS), choices=list(EAMT_CONFIGS))
    parser.add_argument("--v2-ner", type=Path, default=None, help="Locked NER v2 predictions JSONL (M1-full / M1-case-aug)")
    parser.add_argument("--v1-ner", type=Path, default=None, help="Optional v1 Otter B predictions JSONL (else read pred_b_entities)")
    parser.add_argument("--glossary-v1", type=Path, default=None, help="24-entry static v1 glossary JSONL (required for MT-1)")
    parser.add_argument("--glossary-v2", type=Path, default=None, help="365-entry dynamic_glossary_clean.jsonl (required for MT-2..4)")
    parser.add_argument("--doc-entity-table", type=Path, default=None, help="T61 Document Entity Table JSONL (used by MT-4)")
    parser.add_argument("--domains", nargs="*", default=None, help="Optional filter to specific domain(s), e.g. Bat_dong_san")
    parser.add_argument("--sample-ids", nargs="*", default=None, help="Optional filter to specific sample_id(s)")
    parser.add_argument("--model-dir", type=Path, default=None, help="HY-MT2-1.8B A1 merged model dir")
    parser.add_argument("--expected-weights-sha256", default=EXPECTED_A1_SHA256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--generate-missing-baseline", action="store_true")
    parser.add_argument("--baseline-batch-size", type=int, default=8)
    parser.add_argument("--mbr-samples", type=int, default=8)
    parser.add_argument("--mbr-temperature", type=float, default=0.7)
    parser.add_argument("--mbr-top-p", type=float, default=0.6)
    parser.add_argument("--mbr-top-k", type=int, default=20)
    parser.add_argument("--lambda-fix", type=float, default=15.0)
    parser.add_argument("--lambda-base", type=float, default=0.15)
    parser.add_argument("--lambda-doc", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.dry_run and args.model_dir is None:
        parser.error("Provide --model-dir for inference, or pass --dry-run")

    segments = read_jsonl(args.segments)
    if args.domains:
        allowed_domains = set(args.domains)
        segments = [r for r in segments if str(r.get("domain") or "") in allowed_domains]
    if args.sample_ids:
        allowed_samples = set(args.sample_ids)
        segments = [r for r in segments if _resolve_doc_id(r) in allowed_samples]
    if not segments:
        raise ValueError("No segments remaining after filtering")

    v2_ner_by_id: dict[str, list[dict]] = {}
    if args.v2_ner is not None:
        for row in read_jsonl(args.v2_ner):
            v2_ner_by_id[str(row["segment_id"])] = row.get("entities") or []

    v1_ner_by_id: dict[str, list[dict]] | None = None
    if args.v1_ner is not None:
        v1_ner_by_id = {str(r["segment_id"]): (r.get("entities") or []) for r in read_jsonl(args.v1_ner)}

    glossary_v1 = None
    if "MT-1" in args.configs:
        if args.glossary_v1 is None:
            parser.error("MT-1 requires --glossary-v1")
        glossary_v1 = build_glossary_index(load_glossary(args.glossary_v1))

    glossary_v2 = None
    if any(c in args.configs for c in ("MT-2", "MT-3", "MT-4")):
        if args.glossary_v2 is None:
            parser.error("MT-2/MT-3/MT-4 require --glossary-v2")
        glossary_v2 = load_v2_glossary(args.glossary_v2)

    doc_memory = DocumentEntityMemory.from_jsonl(args.doc_entity_table) if args.doc_entity_table else None

    translator = None
    if not args.dry_run:
        translator = HFHyMT2EAMTTranslator(
            args.model_dir,
            device=args.device,
            dtype_name=args.dtype,
            repetition_penalty=args.repetition_penalty,
            expected_weights_sha256=args.expected_weights_sha256,
        )
        translator.load()

    summary = run_eamt_suite(
        segments=segments,
        configs=list(args.configs),
        v2_ner_by_id=v2_ner_by_id,
        v1_ner_by_id=v1_ner_by_id,
        glossary_v1=glossary_v1,
        glossary_v2=glossary_v2,
        doc_memory=doc_memory,
        translator=translator,
        out_dir=args.out_dir,
        dry_run=args.dry_run,
        generate_missing_baseline=args.generate_missing_baseline,
        baseline_batch_size=args.baseline_batch_size,
        mbr_samples=args.mbr_samples,
        mbr_temperature=args.mbr_temperature,
        mbr_top_p=args.mbr_top_p,
        mbr_top_k=args.mbr_top_k,
        lambda_fix=args.lambda_fix,
        lambda_base=args.lambda_base,
        lambda_doc=args.lambda_doc,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
