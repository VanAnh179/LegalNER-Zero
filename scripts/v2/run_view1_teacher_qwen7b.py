"""Run View 1 Teacher (Qwen2.5-7B-Instruct 4-bit 0-shot self-consistency) + Tri-View consensus."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
from time import perf_counter, sleep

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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_qwen_4bit(config: dict, *, device_id: int | None = None):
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
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = {"": f"cuda:{device_id}"} if device_id is not None else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def _generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    texts: list[str],
    *,
    k_runs: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> list[tuple[list[list[dict]], list[str]]]:
    import torch

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=k_runs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )

    batch_runs: list[tuple[list[list[dict]], list[str]]] = []
    for idx, text in enumerate(texts):
        decoded = [
            tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            for seq in outputs[idx * k_runs : (idx + 1) * k_runs]
        ]
        batch_runs.append(([parse_json_entity_response(raw, text) for raw in decoded], decoded))
    return batch_runs


def _generate_worker_items(
    items: list[tuple[int, dict]],
    config: dict,
    *,
    device_id: int | None,
    batch_size: int,
    worker_id: int,
    checkpoint_path: Path | None = None,
) -> list[tuple[int, tuple[list[list[dict]], list[str]]]]:
    import torch

    # Segments finished by an earlier attempt are reused, so a crash only loses the batch in flight.
    finished: dict[int, tuple[list[list[dict]], list[str]]] = {}
    if checkpoint_path is not None and checkpoint_path.is_file():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                finished[int(row["index"])] = (row["runs"], row["raw_text"])
    items = [(i, row) for i, row in items if i not in finished]

    seed = int(config["seed"]) + worker_id
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if worker_id > 0:
        sleep(15 * worker_id)

    t_load = perf_counter()
    model, tokenizer = _load_qwen_4bit(config, device_id=device_id)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        alloc_gb = torch.cuda.memory_allocated(device_id or 0) / (1024**3)
    else:
        alloc_gb = 0.0
    dev_label = f"cuda:{device_id}" if device_id is not None else str(model.device)
    print(
        f"[worker {worker_id} | {dev_label}] Loaded {config['teacher_model']} in {perf_counter() - t_load:.1f}s "
        f"(vram={alloc_gb:.2f} GB) for {len(items)} segments (batch_size={batch_size})",
        flush=True,
    )

    k_runs = int(config["self_consistency_runs"])
    temperature = float(config["temperature"])
    top_p = float(config["top_p"])
    max_new_tokens = int(config["max_new_tokens"])

    # Build strict 0-shot prompts and sort ascending by character length to minimize padding waste.
    prepared: list[tuple[int, str, str]] = []
    for orig_idx, row in items:
        messages = build_teacher_zero_shot_messages(row["text"], row.get("heading", ""))
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prepared.append((orig_idx, prompt, row["text"]))
    prepared.sort(key=lambda item: len(item[1]))

    results: list[tuple[int, tuple[list[list[dict]], list[str]]]] = list(finished.items())
    if finished:
        print(f"[worker {worker_id} | {dev_label}] resumed {len(finished)} segments from {checkpoint_path}", flush=True)

    def generate(prompts: list[str], texts: list[str], k: int) -> list[tuple[list[list[dict]], list[str]]]:
        return _generate_batch(
            model, tokenizer, prompts, texts,
            k_runs=k, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
        )

    def generate_one(prompt: str, text: str) -> tuple[list[list[dict]], list[str]]:
        """One segment; if its k samples do not fit together, draw them one at a time; never raise on OOM."""
        try:
            return generate([prompt], [text], k_runs)[0]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        runs: list[list[dict]] = []
        raws: list[str] = []
        for _ in range(k_runs):
            try:
                seg_runs, seg_raw = generate([prompt], [text], 1)[0]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                seg_runs, seg_raw = [[]], ["<CUDA_OOM: no output>"]
                print(f"[worker {worker_id} | {dev_label}] CUDA OOM on a single sample ({len(prompt)} chars); recorded empty", flush=True)
            runs.extend(seg_runs)
            raws.extend(seg_raw)
        return runs, raws

    checkpoint = checkpoint_path.open("a", encoding="utf-8") if checkpoint_path is not None else None
    t0 = perf_counter()
    done = 0
    total = len(prepared)
    log_every = max(batch_size * 10, 40)
    next_log = log_every

    for start in range(0, total, batch_size):
        chunk = prepared[start : start + batch_size]
        prompts = [p for _, p, _ in chunk]
        texts = [t for _, _, t in chunk]
        try:
            chunk_runs = generate(prompts, texts, k_runs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(
                f"[worker {worker_id} | {dev_label}] CUDA OOM on batch of {len(chunk)}; retrying one-by-one",
                flush=True,
            )
            chunk_runs = [generate_one(p_single, t_single) for p_single, t_single in zip(prompts, texts, strict=True)]

        for (orig_idx, _, _), seg_result in zip(chunk, chunk_runs, strict=True):
            results.append((orig_idx, seg_result))
            if checkpoint is not None:
                checkpoint.write(
                    json.dumps({"index": orig_idx, "runs": seg_result[0], "raw_text": seg_result[1]}, ensure_ascii=False) + "\n"
                )
        if checkpoint is not None:
            checkpoint.flush()

        done += len(chunk)
        if done >= next_log or done == total:
            elapsed = perf_counter() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            print(
                f"[worker {worker_id} | {dev_label}] {done}/{total} segments "
                f"({elapsed:.1f}s elapsed, {rate:.2f} seg/s, ETA {eta / 60:.1f} min)",
                flush=True,
            )
            next_log = done + log_every

    if checkpoint is not None:
        checkpoint.close()
    return results


def _worker_entrypoint(args: tuple) -> list[tuple[int, tuple[list[list[dict]], list[str]]]]:
    items, config, device_id, batch_size, worker_id, checkpoint_path = args
    return _generate_worker_items(
        items,
        config,
        device_id=device_id,
        batch_size=batch_size,
        worker_id=worker_id,
        checkpoint_path=checkpoint_path,
    )


def _generate_all_teacher_runs(
    all_candidates: list[dict],
    config: dict,
    *,
    batch_size: int = 4,
    num_workers: int = 0,
    checkpoint_dir: Path | None = None,
) -> tuple[list[list[list[dict]]], list[list[str]]]:
    """Return (parsed runs, raw model text of each run) per candidate, in input order."""
    import torch

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    workers = num_workers if num_workers > 0 else max(1, gpu_count)
    if gpu_count == 0:
        workers = 1
    else:
        workers = min(workers, gpu_count, max(1, len(all_candidates)))

    indexed = list(enumerate(all_candidates))
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def ckpt(worker_id: int) -> Path | None:
        return None if checkpoint_dir is None else checkpoint_dir / f"view1_checkpoint_worker{worker_id}.jsonl"

    if workers <= 1:
        dev_id = 0 if gpu_count >= 1 else None
        pairs = _generate_worker_items(
            indexed,
            config,
            device_id=dev_id,
            batch_size=batch_size,
            worker_id=0,
            checkpoint_path=ckpt(0),
        )
    else:
        # Pre-download model snapshot once before spawning parallel GPU workers to avoid cache races.
        try:
            from huggingface_hub import snapshot_download

            print(f"[parent] Pre-downloading {config['teacher_model']} before spawning {workers} GPU workers...", flush=True)
            snapshot_download(
                repo_id=config["teacher_model"],
                allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"],
            )
        except Exception as exc:
            print(f"[parent] Pre-download skipped ({exc!r}); workers will download directly.", flush=True)

        # Interleave items across GPUs so each worker gets an even domain/length mix.
        shards = [indexed[w::workers] for w in range(workers)]
        ctx = mp.get_context("spawn")
        tasks = [(shards[w], config, w, batch_size, w, ckpt(w)) for w in range(workers)]
        with ctx.Pool(processes=workers) as pool:
            shard_outputs = pool.map(_worker_entrypoint, tasks)
        pairs = [item for part in shard_outputs for item in part]

    ordered: list[tuple[list[list[dict]], list[str]] | None] = [None] * len(all_candidates)
    for orig_idx, seg_result in pairs:
        ordered[orig_idx] = seg_result
    if any(r is None for r in ordered):
        raise RuntimeError("Missing teacher runs after parallel generation")
    done = [r for r in ordered if r is not None]
    return [runs for runs, _ in done], [raw for _, raw in done]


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


def _count_entities(rows: list[dict]) -> tuple[dict[str, int], dict[str, int]]:
    by_label: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    for row in rows:
        for ent in row["entities"]:
            by_label[ent["label"]] += 1
            by_tier[ent["consensus_tier"]] += 1
    return (
        {"CO_QUAN": by_label["CO_QUAN"], "VAN_BAN": by_label["VAN_BAN"]},
        {"high": by_tier["high"], "medium": by_tier["medium"]},
    )


def run_distillation(
    train_candidates: list[dict],
    dev_candidates: list[dict],
    config: dict,
    out_dir: Path,
    *,
    dry_run: bool = False,
    batch_size: int = 4,
    num_workers: int = 0,
    save_raw_runs: bool = True,
    input_sha256: dict[str, str] | None = None,
    replay_rows: list[dict] | None = None,
) -> dict:
    start_time = perf_counter()
    train_raw: list[list[str]] | None = None
    dev_raw: list[list[str]] | None = None
    if replay_rows is not None:
        # Re-apply View 2/3 to stored View 1 runs: no model is loaded.
        expected = [("train", r["segment_id"]) for r in train_candidates] + [("dev", r["segment_id"]) for r in dev_candidates]
        if [(r["split"], r["segment_id"]) for r in replay_rows] != expected:
            raise ValueError("replay rows do not match the candidate segments and order")
        n_train = len(train_candidates)
        if all("raw_text" in r for r in replay_rows):
            # Re-parse the model's own answers so fixes to View 1 span alignment apply too.
            texts = [r["text"] for r in train_candidates + dev_candidates]
            all_runs = [
                [parse_json_entity_response(raw, text) for raw in row["raw_text"]]
                for row, text in zip(replay_rows, texts, strict=True)
            ]
            train_runs, dev_runs = all_runs[:n_train], all_runs[n_train:]
            train_raw = [r["raw_text"] for r in replay_rows[:n_train]]
            dev_raw = [r["raw_text"] for r in replay_rows[n_train:]]
        else:
            train_runs = [r["runs"] for r in replay_rows[:n_train]]
            dev_runs = [r["runs"] for r in replay_rows[n_train:]]
    elif dry_run:
        train_runs = _mock_teacher_runs(train_candidates, int(config["self_consistency_runs"]))
        dev_runs = _mock_teacher_runs(dev_candidates, int(config["self_consistency_runs"]))
    else:
        combined = train_candidates + dev_candidates
        all_runs, all_raw = _generate_all_teacher_runs(
            combined,
            config,
            batch_size=batch_size,
            num_workers=num_workers,
            checkpoint_dir=out_dir,
        )
        n_train = len(train_candidates)
        train_runs = all_runs[:n_train]
        dev_runs = all_runs[n_train:]
        train_raw, dev_raw = all_raw[:n_train], all_raw[n_train:]

    min_votes = int(config["min_votes"])
    glossary_counts: Counter[tuple[str, str, str]] = Counter()
    hard_negative_rows: list[dict] = []
    hard_negative_types: Counter[str] = Counter()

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
                for hn in result["hard_negatives"]:
                    hard_negative_types[str(hn.get("negative_type", "unknown"))] += 1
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

    if save_raw_runs:
        # raw_text keeps the model's own answer so View 1 parsing and View 3 can be replayed offline.
        raw_rows = []
        for split, cands, runs_list, raw_list in (
            ("train", train_candidates, train_runs, train_raw),
            ("dev", dev_candidates, dev_runs, dev_raw),
        ):
            for i, (row, runs) in enumerate(zip(cands, runs_list, strict=True)):
                raw_row = {"split": split, "segment_id": row["segment_id"], "runs": runs}
                if raw_list is not None:
                    raw_row["raw_text"] = raw_list[i]
                raw_rows.append(raw_row)
        _write_jsonl(out_dir / "view1_raw_runs.jsonl", raw_rows)

    train_by_label, train_by_tier = _count_entities(silver_train)
    dev_by_label, dev_by_tier = _count_entities(silver_dev)

    summary = {
        "dry_run": dry_run,
        "teacher_model": config["teacher_model"],
        "zero_shot_purity": config["zero_shot_purity"],
        "silver_train_segments": len(silver_train),
        "silver_dev_segments": len(silver_dev),
        "silver_train_entities": sum(len(r["entities"]) for r in silver_train),
        "silver_dev_entities": sum(len(r["entities"]) for r in silver_dev),
        "silver_train_entities_by_label": train_by_label,
        "silver_dev_entities_by_label": dev_by_label,
        "silver_train_entities_by_tier": train_by_tier,
        "silver_dev_entities_by_tier": dev_by_tier,
        "hard_negative_segments": len(hard_negative_rows),
        "hard_negatives_by_type": dict(sorted(hard_negative_types.items())),
        "dynamic_glossary_entries": len(glossary_rows),
        "gate1_audit_segments": len(gate1_audit),
        "wall_seconds": round(perf_counter() - start_time, 3),
    }
    if input_sha256:
        summary["input_sha256"] = input_sha256
    if replay_rows is not None:
        summary["replayed_view1_runs"] = True
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-candidates", required=True, type=Path)
    parser.add_argument("--dev-candidates", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/v2/distill_qwen7b_0shot.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v2/silver_distilled"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0, help="0 = auto-detect CUDA GPU count")
    parser.add_argument("--no-save-raw-runs", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Verify prompt purity and consensus pipeline without GPU")
    parser.add_argument(
        "--replay-raw-runs",
        type=Path,
        help="Rebuild the silver files from a saved view1_raw_runs.jsonl with the current View 2/3, without a GPU",
    )
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    input_sha = {
        "train_candidates": _sha256_file(args.train_candidates),
        "dev_candidates": _sha256_file(args.dev_candidates),
    }
    replay_rows = None
    if args.replay_raw_runs:
        replay_rows = _read_jsonl(args.replay_raw_runs)
        input_sha["view1_raw_runs"] = _sha256_file(args.replay_raw_runs)
    summary = run_distillation(
        _read_jsonl(args.train_candidates),
        _read_jsonl(args.dev_candidates),
        config,
        args.out_dir,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        save_raw_runs=not args.no_save_raw_runs,
        input_sha256=input_sha,
        replay_rows=replay_rows,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
