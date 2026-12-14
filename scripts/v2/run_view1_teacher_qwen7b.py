"""Run View 1 Teacher (Qwen2.5-7B-Instruct 4-bit 0-shot self-consistency) + Tri-View consensus."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

from legalner_zero.v2.guideline_schema import (
    build_teacher_zero_shot_messages,
    parse_json_entity_response,
)
from legalner_zero.v2.guideline_verifier import aggregate_triview_consensus


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_qwen_4bit(config: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.get("load_in_4bit", True),
        bnb_4bit_quant_type=config.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model_id = config["teacher_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def _generate_teacher_runs(model, tokenizer, candidates: list[dict], config: dict) -> list[list[list[dict]]]:
    import torch

    k_runs = int(config["self_consistency_runs"])
    temperature = float(config["temperature"])
    top_p = float(config["top_p"])
    max_new_tokens = int(config["max_new_tokens"])
    all_runs: list[list[list[dict]]] = []

    for row in candidates:
        messages = build_teacher_zero_shot_messages(row["text"], row.get("heading", ""))
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        seg_runs: list[list[dict]] = []
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=k_runs,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        for seq in outputs:
            decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            seg_runs.append(parse_json_entity_response(decoded, row["text"]))
        all_runs.append(seg_runs)
    return all_runs


def _mock_teacher_runs(candidates: list[dict], k_runs: int) -> list[list[list[dict]]]:
    """Deterministic offline dry-run exercising prompt purity + Tri-View consensus without GPU."""
    all_runs: list[list[list[dict]]] = []
    for row in candidates:
        # Validate strict 0-shot purity for every candidate prompt even in dry-run mode.
        build_teacher_zero_shot_messages(row["text"], row.get("heading", ""))
        mock_json = json.dumps({"entities": row.get("mock_entities", [])}, ensure_ascii=False)
        parsed = parse_json_entity_response(mock_json, row["text"])
        all_runs.append([parsed for _ in range(k_runs)])
    return all_runs


def run_distillation(
    train_candidates: list[dict],
    dev_candidates: list[dict],
    config: dict,
    out_dir: Path,
    *,
    dry_run: bool = False,
) -> dict:
    start_time = perf_counter()
    if dry_run:
        train_runs = _mock_teacher_runs(train_candidates, int(config["self_consistency_runs"]))
        dev_runs = _mock_teacher_runs(dev_candidates, int(config["self_consistency_runs"]))
    else:
        model, tokenizer = _load_qwen_4bit(config)
        train_runs = _generate_teacher_runs(model, tokenizer, train_candidates, config)
        dev_runs = _generate_teacher_runs(model, tokenizer, dev_candidates, config)

    min_votes = int(config["min_votes"])
    glossary_counts: Counter[tuple[str, str, str]] = Counter()
    hard_negative_rows: list[dict] = []

    def _process_split(cands: list[dict], runs_per_seg: list[list[list[dict]]]) -> list[dict]:
        silver_rows: list[dict] = []
        for row, seg_runs in zip(cands, runs_per_seg, strict=True):
            result = aggregate_triview_consensus(
                row["text"],
                row.get("en_text", ""),
                seg_runs,
                min_votes=min_votes,
                is_document_header=str(row.get("section_id", "")).endswith(":preamble"),
            )
            silver_rows.append(
                {
                    "segment_id": row["segment_id"],
                    "sample_id": row["sample_id"],
                    "domain": row["domain"],
                    "heading": row.get("heading", ""),
                    "text": row["text"],
                    "entities": result["entities"],
                    "hard_negatives": result["hard_negatives"],
                }
            )
            if result["hard_negatives"]:
                hard_negative_rows.append(
                    {
                        "segment_id": row["segment_id"],
                        "text": row["text"],
                        "hard_negatives": result["hard_negatives"],
                    }
                )
            for pair in result["glossary_pairs"]:
                glossary_counts[(pair["vi"], pair["en"], pair["label"])] += 1
        return silver_rows

    silver_train = _process_split(train_candidates, train_runs)
    silver_dev = _process_split(dev_candidates, dev_runs)

    glossary_rows = [
        {"vi": vi, "en": en, "label": label, "frequency": freq}
        for (vi, en, label), freq in glossary_counts.most_common()
    ]

    rng = random.Random(int(config["seed"]))
    audit_pool = [r for r in silver_train if r["entities"]] or silver_train
    gate1_audit = rng.sample(audit_pool, min(30, len(audit_pool)))

    _write_jsonl(out_dir / "silver_train.jsonl", silver_train)
    _write_jsonl(out_dir / "silver_dev.jsonl", silver_dev)
    _write_jsonl(out_dir / "hard_negatives.jsonl", hard_negative_rows)
    _write_jsonl(out_dir / "dynamic_glossary_train.jsonl", glossary_rows)
    _write_jsonl(out_dir / "gate1_audit_30.jsonl", gate1_audit)

    summary = {
        "dry_run": dry_run,
        "teacher_model": config["teacher_model"],
        "zero_shot_purity": config["zero_shot_purity"],
        "silver_train_segments": len(silver_train),
        "silver_dev_segments": len(silver_dev),
        "silver_train_entities": sum(len(r["entities"]) for r in silver_train),
        "silver_dev_entities": sum(len(r["entities"]) for r in silver_dev),
        "hard_negative_segments": len(hard_negative_rows),
        "dynamic_glossary_entries": len(glossary_rows),
        "wall_seconds": round(perf_counter() - start_time, 3),
    }
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-candidates", required=True, type=Path)
    parser.add_argument("--dev-candidates", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/v2/distill_qwen7b_0shot.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v2/silver_distilled"))
    parser.add_argument("--dry-run", action="store_true", help="Verify prompt purity and consensus pipeline without GPU")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary = run_distillation(
        _read_jsonl(args.train_candidates),
        _read_jsonl(args.dev_candidates),
        config,
        args.out_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
