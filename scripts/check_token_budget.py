"""Count Otter input tokens for every public-test segment in configurations A and B.

The pilot runner (run_ner_ab) stops with an error when one input exceeds the
checkpoint limit. This script reports the counts instead, so a sample can be
checked before the real run. Counts follow the runner: prompt + model input,
no truncation, same tokenizer and limit as the loaded checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path

from legalner_zero.ner_context import build_cases


def read_jsonl(path: Path) -> tuple[list[dict], str]:
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8-sig").split("\n") if line.strip()]
    return rows, hashlib.sha256(payload).hexdigest()


def measure(cases, count, mode: str) -> list[int]:
    """Token count of each case's model input in `mode` ("A" or "B"); `count` maps text to a token count."""
    return [count(case.model_input(mode)[0]) for case in cases]


def summarize(cases, tokens: dict[str, list[int]], sample_ids: set[str], limit: int) -> dict:
    ids = [case.segment_id for case in cases]
    summary = {"limit": limit, "pool_segments": len(ids), "sample_segments": len(sample_ids & set(ids)), "modes": {}}
    for mode, counts in tokens.items():
        over = [(i, n) for i, n in zip(ids, counts) if n > limit]
        in_sample = [n for i, n in zip(ids, counts) if i in sample_ids]
        summary["modes"][mode] = {
            "pool_max": max(counts),
            "sample_max": max(in_sample, default=0),
            "pool_over_limit": [{"segment_id": i, "tokens": n} for i, n in over],
            "sample_over_limit": [{"segment_id": i, "tokens": n} for i, n in over if i in sample_ids],
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", required=True, type=Path, help="Full processed public-test JSONL")
    parser.add_argument("--sample", required=True, type=Path, help="Locked sample JSONL (subset of --segments)")
    parser.add_argument("--config", type=Path, default=Path("configs/ner_ab.json"))
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    settings = json.loads(args.config.read_text(encoding="utf-8"))
    pool, pool_hash = read_jsonl(args.segments)
    sample, sample_hash = read_jsonl(args.sample)
    sample_ids = {row["segment_id"] for row in sample}
    if len(sample_ids) != len(sample) or not sample_ids <= {row["segment_id"] for row in pool}:
        raise ValueError("Sample must list unique segment_ids that exist in the segments file")
    cases = build_cases(pool, pool, settings.get("heading_ends", {}))

    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    snapshot = snapshot_download(
        settings["checkpoint"], revision=settings["revision"], allow_patterns=["*.json", "*.py", "*.safetensors"],
    )
    model = AutoModel.from_pretrained(snapshot, trust_remote_code=True).eval()
    prompt = model.build_prompt(list(settings["labels"]))
    limit = model.config.max_seq_length

    def count(text: str) -> int:
        return len(model.tokenizer(prompt + text, truncation=False, verbose=False)["input_ids"])

    tokens = {mode: measure(cases, count, mode) for mode in ("A", "B")}
    summary = summarize(cases, tokens, sample_ids, limit)
    summary["checkpoint"] = {"name": settings["checkpoint"], "revision": settings["revision"]}
    summary["input_hashes"] = {"segments_sha256": pool_hash, "sample_sha256": sample_hash}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "token_budget_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.out_dir / "token_budget_pool.csv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("segment_id,in_sample,chars,tokens_a,tokens_b\n")
        for case, a, b in zip(cases, tokens["A"], tokens["B"]):
            f.write(f"{case.segment_id},{int(case.segment_id in sample_ids)},{len(case.text)},{a},{b}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
