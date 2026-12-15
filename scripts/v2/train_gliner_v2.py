"""Train LegalGLiNER-Zero (M1-mono, M1-biling, or full) on silver_train with tier weights, VAN_BAN balancing, and Hard-Negative Boundary Penalty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

from legalner_zero.v2.gliner_training import (
    TRAIN_MODES,
    build_gliner_training_dataset,
    get_label_maps,
    sha256_file,
    tune_per_label_thresholds,
    verify_not_human_eval_split,
)
from legalner_zero.v2.score_extended import score_extended
from legalner_zero.v2.selective_context import (
    CONTEXT_MODES,
    build_context_input,
    merge_selective_predictions,
    needs_context_trigger,
)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _compute_hard_negative_penalty(
    model,
    batch_inputs: dict,
    batch_records: list[dict],
    label_to_idx: dict[str, int],
    *,
    device,
):
    """Penalize positive span logits at exact hard-negative token spans (start, width, label)."""
    import torch
    import torch.nn.functional as F

    # Try calling the underlying span scorer directly to obtain raw logits of shape (B, L, K, C).
    outputs = model.model(**batch_inputs)
    logits = getattr(outputs, "logits", None)
    if logits is None or logits.ndim != 4:
        return None, 0

    b_size, max_len, max_width, num_classes = logits.shape
    neg_logits = []
    for b_idx, rec in enumerate(batch_records):
        if b_idx >= b_size:
            break
        for hn in rec.get("hard_negatives", []):
            ts = int(hn["tok_start"])
            te = int(hn["tok_end"])
            width = te - ts
            cls_idx = label_to_idx.get(hn["label_text"])
            if cls_idx is None or not (0 <= ts < max_len and 0 <= width < max_width and 0 <= cls_idx < num_classes):
                continue
            neg_logits.append(logits[b_idx, ts, width, cls_idx])

    if not neg_logits:
        return None, 0
    stacked = torch.stack(neg_logits)
    zeros = torch.zeros_like(stacked)
    return F.binary_cross_entropy_with_logits(stacked, zeros), len(neg_logits)


def _predict_row_with_context(
    model,
    row: dict,
    labels: list[str],
    text_to_label: dict[str, str],
    *,
    context_mode: str = "no_context",
    min_threshold: float = 0.25,
) -> list[dict]:
    text = row["text"]
    heading = row.get("heading", "")
    before = row.get("before", "")
    after = row.get("after", "")

    def _run_window(window_text: str, offset: int) -> list[dict]:
        raw = model.predict_entities(window_text, labels, threshold=min_threshold)
        out: list[dict] = []
        end_limit = offset + len(text)
        for p in raw:
            lbl = text_to_label.get(p.get("label", ""))
            if lbl is None:
                continue
            ps, pe = int(p["start"]), int(p["end"])
            if ps >= offset and pe <= end_limit and pe > ps:
                rs, re_ = ps - offset, pe - offset
                out.append(
                    {
                        "start": rs,
                        "end": re_,
                        "text": text[rs:re_],
                        "label": lbl,
                        "score": float(p.get("score", 0.0)),
                    }
                )
        return out

    if context_mode == "no_context":
        return _run_window(text, 0)
    if context_mode != "selective_gating":
        win, off = build_context_input(text, heading, before, after, mode=context_mode)
        return _run_window(win, off)

    base_preds = _run_window(text, 0)
    triggered, _ = needs_context_trigger(text, base_predictions=base_preds)
    if not triggered:
        return base_preds
    win, off = build_context_input(text, heading, before, after, mode="selective_gating")
    ctx_preds = _run_window(win, off)
    return merge_selective_predictions(base_preds, ctx_preds)


def _evaluate_on_silver_dev(
    model,
    dev_rows: list[dict],
    label_style: str,
    *,
    context_mode: str,
    threshold_grid: tuple[float, ...],
) -> tuple[dict, dict, list[dict]]:
    label_to_text, text_to_label = get_label_maps(label_style)
    labels = list(label_to_text.values())
    gold_map = {
        r["segment_id"]: {(e["start"], e["end"], e["label"]) for e in r.get("entities", [])}
        for r in dev_rows
    }

    min_tau = min(0.25, min(threshold_grid))
    scored_by_seg: dict[str, list[dict]] = {}
    for row in dev_rows:
        scored_by_seg[row["segment_id"]] = _predict_row_with_context(
            model,
            row,
            labels,
            text_to_label,
            context_mode=context_mode,
            min_threshold=min_tau,
        )

    tuned = tune_per_label_thresholds(gold_map, scored_by_seg, threshold_grid=threshold_grid)
    taus = tuned["thresholds"]

    pred_map = {}
    pred_rows = []
    for row in dev_rows:
        sid = row["segment_id"]
        kept = [
            {
                "start": p["start"],
                "end": p["end"],
                "text": p["text"],
                "label": p["label"],
                "score": round(p["score"], 6),
            }
            for p in scored_by_seg[sid]
            if p["score"] >= taus[p["label"]]
        ]
        pred_map[sid] = {(p["start"], p["end"], p["label"]) for p in kept}
        pred_rows.append({"segment_id": sid, "text": row["text"], "entities": kept})

    ext = score_extended(gold_map, pred_map, threshold=0.5)
    return tuned, ext, pred_rows


def train_gliner(
    train_rows: list[dict],
    dev_rows: list[dict],
    config: dict,
    out_dir: Path,
    *,
    mode: str = "full",
    context_mode: str = "no_context",
    dry_run: bool = False,
    input_sha256: dict[str, str] | None = None,
) -> dict:
    t_start = perf_counter()
    label_style = config.get("label_style", "en_desc")
    seed = int(config["seed"])

    records, data_stats = build_gliner_training_dataset(
        train_rows,
        mode=mode,
        label_style=label_style,
        high_weight=float(config.get("high_weight", 1.0)),
        medium_weight=float(config.get("medium_weight", 0.5)),
        van_ban_weight=float(config.get("van_ban_weight", 2.0)),
        van_ban_oversample=int(config.get("van_ban_oversample", 2)),
        hard_neg_weight=float(config.get("hard_neg_weight", 1.5)),
        seed=seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        summary = {
            "dry_run": True,
            "mode": mode,
            "backbone": config["backbone"],
            "context_mode": context_mode,
            "zero_shot_purity": config["zero_shot_purity"],
            "data_stats": data_stats,
            "silver_dev_segments": len(dev_rows),
            "wall_seconds": round(perf_counter() - t_start, 3),
        }
        if input_sha256:
            summary["input_sha256"] = input_sha256
        (out_dir / "train_gliner_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary

    import torch
    from gliner import GLiNER
    from gliner.data_processing.collator import DataCollator
    from transformers import get_cosine_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GLiNER.from_pretrained(config["backbone"])
    model.to(device)

    label_to_text, _ = get_label_maps(label_style)
    all_label_texts = list(label_to_text.values())
    label_to_idx = {txt: idx for idx, txt in enumerate(all_label_texts)}

    collator = DataCollator(
        model.config,
        data_processor=model.data_processor,
        prepare_labels=True,
    )

    epochs = int(config.get("epochs", 6))
    batch_size = int(config.get("batch_size", 8))
    grad_accum = int(config.get("grad_accum", 2))
    lr_encoder = float(config.get("lr_encoder", 1e-5))
    lr_others = float(config.get("lr_others", 5e-5))
    weight_decay = float(config.get("weight_decay", 0.01))
    warmup_ratio = float(config.get("warmup_ratio", 0.1))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    hard_neg_weight = float(config.get("hard_neg_weight", 1.5)) if mode == "full" else 0.0
    threshold_grid = tuple(float(x) for x in config.get("threshold_grid", [0.30, 0.40, 0.50, 0.60, 0.70]))

    encoder_params, other_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "token_rep_layer" in name or "encoder" in name:
            encoder_params.append(param)
        else:
            other_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr_encoder, "weight_decay": weight_decay},
            {"params": other_params, "lr": lr_others, "weight_decay": weight_decay},
        ]
    )
    steps_per_epoch = max(1, (len(records) + batch_size - 1) // batch_size)
    total_opt_steps = max(1, (steps_per_epoch * epochs + grad_accum - 1) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_opt_steps * warmup_ratio),
        num_training_steps=total_opt_steps,
    )

    epoch_history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    best_thresholds = {"CO_QUAN": 0.5, "VAN_BAN": 0.5}
    best_dev_preds: list[dict] = []
    rng = random.Random(seed)

    for epoch in range(1, epochs + 1):
        t_ep = perf_counter()
        model.train()
        rng.shuffle(records)
        optimizer.zero_grad()

        running_loss = 0.0
        running_hn_loss = 0.0
        hn_spans_penalized = 0
        num_batches = 0

        for step, start in enumerate(range(0, len(records), batch_size), start=1):
            batch_recs = records[start : start + batch_size]
            gliner_batch = [
                {
                    "tokenized_text": r["tokenized_text"],
                    "ner": r["ner"],
                    "label": all_label_texts,
                }
                for r in batch_recs
            ]
            batch_inputs = collator(gliner_batch)
            batch_inputs = {
                k: v.to(device) if hasattr(v, "to") else v
                for k, v in batch_inputs.items()
            }

            outputs = model(**batch_inputs)
            base_loss = outputs.loss
            # Apply batch-level sample weight (tier high=1.0/medium=0.5 & VAN_BAN class weight).
            mean_weight = sum(float(r["sample_weight"]) for r in batch_recs) / len(batch_recs)
            loss = base_loss * mean_weight

            if hard_neg_weight > 0.0:
                hn_loss, n_hn = _compute_hard_negative_penalty(
                    model, batch_inputs, batch_recs, label_to_idx, device=device
                )
                if hn_loss is not None:
                    loss = loss + hard_neg_weight * hn_loss
                    running_hn_loss += float(hn_loss.detach().cpu())
                    hn_spans_penalized += n_hn

            (loss / grad_accum).backward()
            running_loss += float(loss.detach().cpu())
            num_batches += 1

            if step % grad_accum == 0 or step == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        model.eval()
        tuned, ext, dev_preds = _evaluate_on_silver_dev(
            model,
            dev_rows,
            label_style,
            context_mode=context_mode,
            threshold_grid=threshold_grid,
        )
        dev_f1 = ext["micro"]["exact"]["f1"] or 0.0
        ep_ckpt = out_dir / f"checkpoint_epoch_{epoch}"
        model.save_pretrained(str(ep_ckpt))

        ep_record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(num_batches, 1), 6),
            "hard_neg_loss": round(running_hn_loss / max(num_batches, 1), 6),
            "hard_neg_spans_penalized": hn_spans_penalized,
            "silver_dev_exact_f1": round(dev_f1, 6),
            "silver_dev_iou_f1": round(ext["micro"]["iou"]["f1"] or 0.0, 6),
            "silver_dev_co_quan_f1": round(ext["CO_QUAN"]["exact"]["f1"] or 0.0, 6),
            "silver_dev_van_ban_f1": round(ext["VAN_BAN"]["exact"]["f1"] or 0.0, 6),
            "tuned_thresholds": tuned["thresholds"],
            "epoch_seconds": round(perf_counter() - t_ep, 2),
        }
        epoch_history.append(ep_record)
        print(f"[epoch {epoch}/{epochs}] {json.dumps(ep_record, ensure_ascii=False)}", flush=True)

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch
            best_thresholds = tuned["thresholds"]
            best_dev_preds = dev_preds
            model.save_pretrained(str(out_dir / "best_model"))

    _write_jsonl(out_dir / "silver_dev_predictions.jsonl", best_dev_preds)
    summary = {
        "dry_run": False,
        "mode": mode,
        "backbone": config["backbone"],
        "label_style": label_style,
        "context_mode": context_mode,
        "device": str(device),
        "zero_shot_purity": config["zero_shot_purity"],
        "data_stats": data_stats,
        "best_epoch": best_epoch,
        "best_silver_dev_exact_f1": round(best_f1, 6),
        "best_thresholds": best_thresholds,
        "epochs": epoch_history,
        "wall_seconds": round(perf_counter() - t_start, 3),
    }
    if input_sha256:
        summary["input_sha256"] = input_sha256
    (out_dir / "train_gliner_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", required=True, type=Path, help="silver_train.jsonl or silver_train_mono.jsonl")
    parser.add_argument("--dev-jsonl", required=True, type=Path, help="silver_dev.jsonl (never dev40!)")
    parser.add_argument("--config", type=Path, default=Path("configs/v2/train_gliner_v2.json"))
    parser.add_argument("--mode", default="full", choices=TRAIN_MODES)
    parser.add_argument("--context-mode", default="no_context", choices=CONTEXT_MODES)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v2/models/gliner_v2"))
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset, weights, and hard negatives without GPU")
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
    summary = train_gliner(
        train_rows,
        dev_rows,
        config,
        args.out_dir,
        mode=args.mode,
        context_mode=args.context_mode,
        dry_run=args.dry_run,
        input_sha256=input_sha,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
