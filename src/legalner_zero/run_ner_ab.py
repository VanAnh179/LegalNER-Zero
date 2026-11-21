"""Run Otter for both inputs of a paired legal NER experiment."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .ner_context import Case, Neighbor, build_cases, project_entities


def read_jsonl(path: Path) -> tuple[list[dict], str]:
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8-sig").split("\n") if line.strip()]
    return rows, hashlib.sha256(payload).hexdigest()


def input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--segments", required=True, type=Path, help="Full processed JSONL, including neighbor rows")
    parser.add_argument("--targets", required=True, type=Path, help="JSONL of target segment IDs or full rows")
    parser.add_argument("--config", type=Path, default=Path("configs/ner_ab.json"))
    parser.add_argument("--batch-size", type=int, default=4)


def prepare_inputs(args: argparse.Namespace) -> dict:
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    threshold = settings["threshold"]
    if (
        type(threshold) not in (float, int) or not 0 <= threshold <= 1
        or len(settings["labels"]) != 2 or set(settings["labels"].values()) != {"CO_QUAN", "VAN_BAN"}
        or not re.fullmatch(r"[0-9a-f]{40}", settings["revision"])
    ):
        raise ValueError("Invalid threshold, labels, or checkpoint revision in config")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    source, source_hash = read_jsonl(args.segments)
    targets, target_hash = read_jsonl(args.targets)
    cases = build_cases(source, targets, settings.get("heading_ends", {}))
    return {
        "settings": settings,
        "cases": [asdict(case) for case in cases],
        "batch_size": args.batch_size,
        "input_hashes": {"segments_sha256": source_hash, "targets_sha256": target_hash},
    }


def check_token_budget(model, cases: list[Case], mode: str, labels: list[str]) -> list[int]:
    prompt = model.build_prompt(labels)
    tokenizer = model.tokenizer
    limit = model.config.max_seq_length
    counts = []
    for case in cases:
        text, _ = case.model_input(mode)
        count = len(tokenizer(prompt + text, truncation=False, verbose=False)["input_ids"])
        if count > limit:
            raise ValueError(f"{case.segment_id} in {mode} needs {count} tokens; the checkpoint limit is {limit}")
        counts.append(count)
    return counts


def infer_mode(model, cases: list[Case], mode: str, settings: dict, batch_size: int):
    model_inputs = [case.model_input(mode) for case in cases]
    start = perf_counter()
    raw = model.predict(
        [item[0] for item in model_inputs],
        labels=list(settings["labels"]),
        threshold=settings["threshold"],
        batch_size=batch_size,
    )
    seconds = perf_counter() - start
    rows, audit = [], []
    for case, (model_text, offset), predictions in zip(cases, model_inputs, raw, strict=True):
        entities, rejected = project_entities(predictions, model_text, case.text, offset, settings["labels"])
        rows.append({"segment_id": case.segment_id, "text": case.text, "entities": entities})
        if mode == "B":
            audit.append({
                "segment_id": case.segment_id,
                "section_id": case.section_id,
                "heading": case.heading,
                "before": asdict(case.before) if case.before else None,
                "after": asdict(case.after) if case.after else None,
                "target_window": [offset, offset + len(case.text)],
                "raw_count": len(predictions),
                "rejected": rejected,
            })
    return rows, audit, seconds


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_experiment(payload: dict, out_dir: Path, device: str) -> dict:
    if out_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {out_dir}")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    settings = payload["settings"]
    cases = [Case(
        item["segment_id"], item["section_id"], item["text"], item["heading"],
        Neighbor(**item["before"]) if item["before"] else None,
        Neighbor(**item["after"]) if item["after"] else None,
    ) for item in payload["cases"]]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is available")
    snapshot = snapshot_download(
        settings["checkpoint"], revision=settings["revision"], allow_patterns=["*.json", "*.py", "*.safetensors"],
    )
    model = AutoModel.from_pretrained(snapshot, trust_remote_code=True).to(device).eval()
    prompts = list(settings["labels"])
    lengths = {mode: check_token_budget(model, cases, mode, prompts) for mode in ("A", "B")}
    summary = {
        "checkpoint": settings["checkpoint"], "revision": settings["revision"],
        "threshold": settings["threshold"], "labels": settings["labels"], "targets": len(cases),
        "batch_size": payload["batch_size"], "input_hashes": payload["input_hashes"],
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "cuda": torch.version.cuda if device == "cuda" else None,
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("torch", "transformers", "huggingface-hub", "tokenizers", "safetensors")},
        "modes": {},
    }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent, prefix="ner-ab-") as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        for mode in ("A", "B"):
            rows, audit, seconds = infer_mode(model, cases, mode, settings, payload["batch_size"])
            write_jsonl(staged / f"predictions_{mode.lower()}.jsonl", rows)
            summary["modes"][mode] = {
                "entity_count": sum(len(row["entities"]) for row in rows),
                "max_input_tokens": max(lengths[mode]),
                "inference_seconds": round(seconds, 3),
            }
            if audit:
                write_jsonl(staged / "context_audit.jsonl", audit)
                summary["modes"]["B"].update({
                    "heading_count": sum(bool(row["heading"]) for row in audit),
                    "with_context_count": sum(any((row["heading"], row["before"], row["after"])) for row in audit),
                    "before_count": sum(row["before"] is not None for row in audit),
                    "after_count": sum(row["after"] is not None for row in audit),
                    "rejected_count": sum(len(row["rejected"]) for row in audit),
                })
        (staged / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.rename(out_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    result = run_experiment(prepare_inputs(args), args.out_dir, args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
