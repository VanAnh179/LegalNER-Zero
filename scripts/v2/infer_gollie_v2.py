"""Decode LegalGoLLIE-Zero (QLoRA adapter or base 0-shot model) and project JSON outputs back to [start, end) spans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from legalner_zero.v2.gollie_training import (
    build_gollie_messages_for_context,
    decode_and_project_gollie_output,
    format_gollie_target_json,
)
from legalner_zero.v2.selective_context import CONTEXT_MODES


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_gollie_inference(
    rows: list[dict],
    *,
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    adapter_dir: Path | None = None,
    context_mode: str = "heading_only",
    apply_view3: bool = False,
    batch_size: int = 4,
    max_new_tokens: int = 512,
    dry_run: bool = False,
) -> tuple[list[dict], dict]:
    t0 = perf_counter()
    # Validate strict K=0 purity on every input segment before any decoding.
    messages_list = [build_gollie_messages_for_context(row, context_mode=context_mode) for row in rows]

    predictions: list[dict] = []
    if dry_run:
        for row in rows:
            raw_json = row.get("mock_raw_output")
            if not isinstance(raw_json, str):
                raw_json = format_gollie_target_json(row.get("mock_entities", row.get("entities", [])))
            entities = decode_and_project_gollie_output(
                raw_json,
                row["text"],
                apply_view3=apply_view3,
                is_document_header=str(row.get("section_id", "")).endswith(":preamble"),
            )
            predictions.append(
                {
                    "segment_id": row["segment_id"],
                    "text": row["text"],
                    "entities": entities,
                    "raw_output": raw_json,
                }
            )
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        tok_source = str(adapter_dir) if (adapter_dir and (adapter_dir / "tokenizer_config.json").is_file()) else base_model
        tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.do_sample = False
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(gen_cfg, attr):
                    setattr(gen_cfg, attr, None)

        prompts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in messages_list
        ]

        def _decode_chunk(chunk_rows: list[dict], chunk_prompts: list[str]) -> list[dict]:
            inputs = tokenizer(chunk_prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            chunk_out: list[dict] = []
            for row, seq in zip(chunk_rows, outputs, strict=True):
                decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
                entities = decode_and_project_gollie_output(
                    decoded,
                    row["text"],
                    apply_view3=apply_view3,
                    is_document_header=str(row.get("section_id", "")).endswith(":preamble"),
                )
                chunk_out.append(
                    {
                        "segment_id": row["segment_id"],
                        "text": row["text"],
                        "entities": entities,
                        "raw_output": decoded,
                    }
                )
            return chunk_out

        oom_fallbacks = 0
        for start in range(0, len(rows), batch_size):
            c_rows = rows[start : start + batch_size]
            c_prompts = prompts[start : start + batch_size]
            try:
                predictions.extend(_decode_chunk(c_rows, c_prompts))
            except torch.cuda.OutOfMemoryError:
                oom_fallbacks += 1
                torch.cuda.empty_cache()
                for r_one, p_one in zip(c_rows, c_prompts, strict=True):
                    predictions.extend(_decode_chunk([r_one], [p_one]))
            done = len(predictions)
            if done % 40 == 0 or done == len(rows):
                elapsed = perf_counter() - t0
                eta = elapsed * (len(rows) - done) / max(done, 1)
                print(
                    f"[infer {base_model}] {done}/{len(rows)} elapsed={elapsed:.1f}s eta={eta:.1f}s oom_fb={oom_fallbacks}",
                    flush=True,
                )

    total_entities = sum(len(p["entities"]) for p in predictions)
    summary = {
        "dry_run": dry_run,
        "base_model": base_model,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "context_mode": context_mode,
        "apply_view3": apply_view3,
        "segments": len(predictions),
        "predicted_entities": total_entities,
        "wall_seconds": round(perf_counter() - t0, 3),
    }
    return predictions, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input segments JSONL")
    parser.add_argument("--out", required=True, type=Path, help="Output predictions JSONL (score_extended format)")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Optional LoRA adapter directory (omit for 0-shot base)")
    parser.add_argument("--context-mode", default="heading_only", choices=CONTEXT_MODES)
    parser.add_argument("--apply-view3", action="store_true", help="Apply deterministic View 3 post-calibration")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional path to save summary JSON")
    parser.add_argument("--dry-run", action="store_true", help="Verify prompt purity and [start, end) projection without GPU")
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.input)
    predictions, summary = run_gollie_inference(
        rows,
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        context_mode=args.context_mode,
        apply_view3=args.apply_view3,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        dry_run=args.dry_run,
    )
    _write_jsonl(args.out, predictions)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
