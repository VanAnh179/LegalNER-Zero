"""Fine-tune LegalGoLLIE-Zero (Qwen/Qwen2.5-3B-Instruct 4-bit QLoRA, r=16, alpha=32, 3 epochs, K=0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

from legalner_zero.v2.gliner_training import sha256_file, verify_not_human_eval_split
from legalner_zero.v2.gollie_training import (
    build_gollie_messages_for_context,
    build_gollie_sft_dataset,
    decode_and_project_gollie_output,
    mask_prompt_labels,
)
from legalner_zero.v2.score_extended import score_extended
from legalner_zero.v2.selective_context import CONTEXT_MODES


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _encode_sft_example(tokenizer, example: dict, max_seq_length: int) -> dict | None:
    prompt_str = tokenizer.apply_chat_template(
        example["prompt_messages"], tokenize=False, add_generation_prompt=True
    )
    full_str = tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False
    )
    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_seq_length:
        if len(prompt_ids) >= max_seq_length - 16:
            return None
        full_ids = full_ids[:max_seq_length]
    labels = mask_prompt_labels(full_ids, len(prompt_ids))
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "sample_weight": float(example["sample_weight"]),
    }


def _set_use_cache(model, enabled: bool) -> None:
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = enabled
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        base = get_base()
        if hasattr(base, "config") and hasattr(base.config, "use_cache"):
            base.config.use_cache = enabled


def _configure_greedy_generation(model) -> None:
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_cfg, attr):
                setattr(gen_cfg, attr, None)


def _evaluate_gollie_on_dev(
    model,
    tokenizer,
    dev_rows: list[dict],
    *,
    context_mode: str,
    max_new_tokens: int,
    batch_size: int = 8,
) -> tuple[dict, dict, list[dict]]:
    import torch

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    _configure_greedy_generation(model)

    prompts = []
    for row in dev_rows:
        msgs = build_gollie_messages_for_context(row, context_mode=context_mode)
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    pred_rows: list[dict] = []
    pred_map_raw: dict[str, set[tuple[int, int, str]]] = {}
    pred_map_v3: dict[str, set[tuple[int, int, str]]] = {}
    gold_map = {
        r["segment_id"]: {(e["start"], e["end"], e["label"]) for e in r.get("entities", [])}
        for r in dev_rows
    }

    def _decode_chunk(chunk_rows: list[dict], chunk_prompts: list[str]) -> None:
        inputs = tokenizer(chunk_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        for row, seq in zip(chunk_rows, outputs, strict=True):
            decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            is_hdr = str(row.get("section_id", "")).endswith(":preamble")
            ents_raw = decode_and_project_gollie_output(
                decoded,
                row["text"],
                apply_view3=False,
                is_document_header=is_hdr,
            )
            ents_v3 = decode_and_project_gollie_output(
                decoded,
                row["text"],
                apply_view3=True,
                is_document_header=is_hdr,
            )
            pred_rows.append(
                {
                    "segment_id": row["segment_id"],
                    "text": row["text"],
                    "entities": ents_raw,
                    "entities_view3": ents_v3,
                    "raw_output": decoded,
                }
            )
            pred_map_raw[row["segment_id"]] = {(e["start"], e["end"], e["label"]) for e in ents_raw}
            pred_map_v3[row["segment_id"]] = {(e["start"], e["end"], e["label"]) for e in ents_v3}

    for start in range(0, len(dev_rows), batch_size):
        chunk_rows = dev_rows[start : start + batch_size]
        chunk_prompts = prompts[start : start + batch_size]
        try:
            _decode_chunk(chunk_rows, chunk_prompts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for r_one, p_one in zip(chunk_rows, chunk_prompts, strict=True):
                _decode_chunk([r_one], [p_one])

    tokenizer.padding_side = orig_padding_side
    return (
        score_extended(gold_map, pred_map_raw, threshold=0.5),
        score_extended(gold_map, pred_map_v3, threshold=0.5),
        pred_rows,
    )


def train_gollie_qlora(
    train_rows: list[dict],
    dev_rows: list[dict],
    config: dict,
    out_dir: Path,
    *,
    context_mode: str | None = None,
    dry_run: bool = False,
    input_sha256: dict[str, str] | None = None,
) -> dict:
    t_start = perf_counter()
    ctx_mode = context_mode or config.get("context_mode", "heading_only")
    seed = int(config["seed"])

    sft_examples, sft_stats = build_gollie_sft_dataset(
        train_rows,
        context_mode=ctx_mode,
        high_weight=float(config.get("high_weight", 1.0)),
        medium_weight=float(config.get("medium_weight", 0.5)),
        keep_all_empty=bool(config.get("keep_all_empty", True)),
        seed=seed,
    )

    # Validate strict K=0 purity on every dev prompt as well.
    for row in dev_rows:
        build_gollie_messages_for_context(row, context_mode=ctx_mode)

    out_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        # Exercise round-trip JSON decoding & span projection on every training example.
        roundtrip_spans = 0
        roundtrip_mismatches = 0
        for row, ex in zip(train_rows, sft_examples, strict=False):
            projected = decode_and_project_gollie_output(ex["target_json"], ex["text"])
            roundtrip_spans += len(projected)
            for span in projected:
                if ex["text"][span["start"] : span["end"]] != span["text"]:
                    roundtrip_mismatches += 1
        summary = {
            "dry_run": True,
            "base_model": config["base_model"],
            "lora": {
                "r": int(config["lora_r"]),
                "alpha": int(config["lora_alpha"]),
                "dropout": float(config["lora_dropout"]),
                "target_modules": list(config["lora_target_modules"]),
            },
            "epochs": int(config["epochs"]),
            "context_mode": ctx_mode,
            "zero_shot_purity": config["zero_shot_purity"],
            "sft_stats": sft_stats,
            "dev_prompts_purity_verified": len(dev_rows),
            "roundtrip_projected_spans": roundtrip_spans,
            "roundtrip_offset_mismatches": roundtrip_mismatches,
            "wall_seconds": round(perf_counter() - t_start, 3),
        }
        if input_sha256:
            summary["input_sha256"] = input_sha256
        (out_dir / "train_gollie_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_id = config["base_model"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(config.get("load_in_4bit", True)),
        bnb_4bit_quant_type=config.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=bool(config.get("bnb_4bit_use_double_quant", True)),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    device_map = {"": 0} if torch.cuda.is_available() else None
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_cfg = LoraConfig(
        r=int(config.get("lora_r", 16)),
        lora_alpha=int(config.get("lora_alpha", 32)),
        lora_dropout=float(config.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(config["lora_target_modules"]),
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    max_seq_len = int(config.get("max_seq_length", 3072))
    encoded = [e for ex in sft_examples if (e := _encode_sft_example(tokenizer, ex, max_seq_len)) is not None]
    if not encoded:
        raise RuntimeError("No SFT examples remained after max_seq_length filtering")
    max_encoded_len = max(len(e["input_ids"]) for e in encoded)
    print(
        f"[setup] encoded={len(encoded)}/{len(sft_examples)} max_tokens={max_encoded_len} (limit={max_seq_len})",
        flush=True,
    )

    epochs = int(config.get("epochs", 3))
    batch_size = int(config.get("batch_size", 2))
    grad_accum = int(config.get("grad_accum", 8))
    lr = float(config.get("learning_rate", 2e-4))
    weight_decay = float(config.get("weight_decay", 0.01))
    warmup_ratio = float(config.get("warmup_ratio", 0.05))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    max_new_tokens = int(config.get("max_new_tokens", 512))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    steps_per_epoch = max(1, (len(encoded) + batch_size - 1) // batch_size)
    total_opt_steps = max(1, (steps_per_epoch * epochs + grad_accum - 1) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_opt_steps * warmup_ratio),
        num_training_steps=total_opt_steps,
    )

    pad_id = tokenizer.pad_token_id
    rng = random.Random(seed)
    epoch_history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    best_dev_preds: list[dict] = []

    def _forward_and_backward_chunk(chunk: list[dict], scale: float) -> float:
        max_len = max(len(item["input_ids"]) for item in chunk)
        input_ids = torch.tensor(
            [item["input_ids"] + [pad_id] * (max_len - len(item["input_ids"])) for item in chunk],
            dtype=torch.long,
            device=model.device,
        )
        attention_mask = torch.tensor(
            [item["attention_mask"] + [0] * (max_len - len(item["attention_mask"])) for item in chunk],
            dtype=torch.long,
            device=model.device,
        )
        labels = torch.tensor(
            [item["labels"] + [-100] * (max_len - len(item["labels"])) for item in chunk],
            dtype=torch.long,
            device=model.device,
        )
        weights = torch.tensor([item["sample_weight"] for item in chunk], dtype=torch.float32, device=model.device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        # Slice logits strictly to non-masked assistant completion tokens to avoid multi-GB full-sequence softmax buffers.
        per_sample_losses = []
        for idx in range(input_ids.size(0)):
            s_labels = labels[idx, 1:]
            valid_pos = s_labels != -100
            if not bool(valid_pos.any()):
                per_sample_losses.append(outputs.logits[idx, 0, 0] * 0.0)
                continue
            s_logits = outputs.logits[idx, :-1, :][valid_pos]
            per_sample_losses.append(F.cross_entropy(s_logits, s_labels[valid_pos], reduction="mean"))
        per_sample = torch.stack(per_sample_losses)
        loss = (per_sample * weights).sum() / weights.sum().clamp(min=1e-6)
        (loss * scale).backward()
        return float(loss.detach().cpu())

    def _write_summary_snapshot() -> dict:
        snapshot = {
            "dry_run": False,
            "base_model": model_id,
            "lora": {
                "r": int(config.get("lora_r", 16)),
                "alpha": int(config.get("lora_alpha", 32)),
                "dropout": float(config.get("lora_dropout", 0.05)),
                "target_modules": list(config["lora_target_modules"]),
            },
            "max_seq_length": max_seq_len,
            "max_encoded_tokens": max_encoded_len,
            "context_mode": ctx_mode,
            "zero_shot_purity": config["zero_shot_purity"],
            "sft_stats": sft_stats,
            "encoded_examples": len(encoded),
            "best_epoch": best_epoch,
            "best_silver_dev_exact_f1": round(best_f1, 6) if best_f1 >= 0.0 else None,
            "epochs": epoch_history,
            "wall_seconds": round(perf_counter() - t_start, 3),
        }
        if input_sha256:
            snapshot["input_sha256"] = input_sha256
        tmp_path = out_dir / "train_gollie_summary.json.tmp"
        tmp_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(out_dir / "train_gollie_summary.json")
        return snapshot

    oom_fallbacks = 0
    for epoch in range(1, epochs + 1):
        t_ep = perf_counter()
        model.train()
        _set_use_cache(model, False)
        rng.shuffle(encoded)
        optimizer.zero_grad()

        running_loss = 0.0
        num_batches = 0
        for step, start in enumerate(range(0, len(encoded), batch_size), start=1):
            batch = encoded[start : start + batch_size]
            try:
                step_loss = _forward_and_backward_chunk(batch, 1.0 / grad_accum)
            except torch.cuda.OutOfMemoryError:
                oom_fallbacks += 1
                torch.cuda.empty_cache()
                total_w = sum(item["sample_weight"] for item in batch) or 1.0
                step_loss = 0.0
                for item in batch:
                    item_frac = item["sample_weight"] / total_w
                    step_loss += item_frac * _forward_and_backward_chunk([item], item_frac / grad_accum)
            running_loss += step_loss
            num_batches += 1

            if step % grad_accum == 0 or step == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 100 == 0 or step == steps_per_epoch:
                elapsed = perf_counter() - t_ep
                eta = elapsed * (steps_per_epoch - step) / max(step, 1)
                print(
                    f"[epoch {epoch}/{epochs} step {step}/{steps_per_epoch}] "
                    f"avg_loss={running_loss / num_batches:.4f} elapsed={elapsed:.1f}s eta={eta:.1f}s oom_fb={oom_fallbacks}",
                    flush=True,
                )

        # Save LoRA adapter checkpoint at EVERY epoch.
        ckpt_dir = out_dir / f"checkpoint_epoch_{epoch}"
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))

        _set_use_cache(model, True)
        dev_ext, dev_ext_v3, dev_preds = _evaluate_gollie_on_dev(
            model,
            tokenizer,
            dev_rows,
            context_mode=ctx_mode,
            max_new_tokens=max_new_tokens,
        )
        dev_f1 = dev_ext["micro"]["exact"]["f1"] or 0.0
        ep_record = {
            "epoch": epoch,
            "checkpoint": ckpt_dir.name,
            "train_loss": round(running_loss / max(num_batches, 1), 6),
            "oom_fallbacks_cumulative": oom_fallbacks,
            "silver_dev_exact_f1": round(dev_f1, 6),
            "silver_dev_exact_precision": round(dev_ext["micro"]["exact"]["precision"] or 0.0, 6),
            "silver_dev_exact_recall": round(dev_ext["micro"]["exact"]["recall"] or 0.0, 6),
            "silver_dev_iou_f1": round(dev_ext["micro"]["iou"]["f1"] or 0.0, 6),
            "silver_dev_co_quan_f1": round(dev_ext["CO_QUAN"]["exact"]["f1"] or 0.0, 6),
            "silver_dev_van_ban_f1": round(dev_ext["VAN_BAN"]["exact"]["f1"] or 0.0, 6),
            "silver_dev_errors": dev_ext["micro"]["errors"],
            "silver_dev_view3_exact_f1": round(dev_ext_v3["micro"]["exact"]["f1"] or 0.0, 6),
            "silver_dev_view3_iou_f1": round(dev_ext_v3["micro"]["iou"]["f1"] or 0.0, 6),
            "epoch_seconds": round(perf_counter() - t_ep, 2),
        }
        epoch_history.append(ep_record)
        print(f"[epoch {epoch}/{epochs}] {json.dumps(ep_record, ensure_ascii=False)}", flush=True)

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch
            best_dev_preds = dev_preds
            best_dir = out_dir / "best_adapter"
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))
            _write_jsonl(out_dir / "silver_dev_predictions.jsonl", best_dev_preds)

        _write_summary_snapshot()

    _write_jsonl(out_dir / "silver_dev_predictions.jsonl", best_dev_preds)
    summary = _write_summary_snapshot()
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", required=True, type=Path, help="silver_train.jsonl (never dev40/test120!)")
    parser.add_argument("--dev-jsonl", required=True, type=Path, help="silver_dev.jsonl (never dev40/test120!)")
    parser.add_argument("--config", type=Path, default=Path("configs/v2/train_gollie_qlora.json"))
    parser.add_argument("--context-mode", choices=CONTEXT_MODES, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v2/models/gollie_qlora"))
    parser.add_argument("--dry-run", action="store_true", help="Verify K=0 purity, empty+hard-neg retention, and span projection")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    train_rows = _read_jsonl(args.train_jsonl)
    dev_rows = _read_jsonl(args.dev_jsonl)
    verify_not_human_eval_split(args.train_jsonl, train_rows)
    verify_not_human_eval_split(args.dev_jsonl, dev_rows)

    input_sha = {
        "train_jsonl": sha256_file(args.train_jsonl),
        "dev_jsonl": sha256_file(args.dev_jsonl),
    }
    summary = train_gollie_qlora(
        train_rows,
        dev_rows,
        config,
        args.out_dir,
        context_mode=args.context_mode,
        dry_run=args.dry_run,
        input_sha256=input_sha,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
