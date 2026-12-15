"""Generate offline M1-mono silver training data from view1_raw_runs.jsonl (0 GPU seconds)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from legalner_zero.v2.gliner_training import (
    build_silver_mono_from_raw_runs,
    sha256_file,
    verify_not_human_eval_split,
)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-candidates",
        type=Path,
        default=Path("outputs/v2/silver_candidates/silver_train_candidates.jsonl"),
    )
    parser.add_argument(
        "--raw-runs",
        type=Path,
        default=Path("outputs/v2/silver_distilled/view1_raw_runs.jsonl"),
    )
    parser.add_argument("--split", default="train", choices=("train", "dev"))
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/v2/silver_distilled/silver_train_mono.jsonl"),
    )
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=Path("outputs/v2/silver_distilled/silver_train_mono_stats.json"),
    )
    args = parser.parse_args(argv)

    candidates = _read_jsonl(args.train_candidates)
    verify_not_human_eval_split(args.train_candidates, candidates)
    raw_runs = _read_jsonl(args.raw_runs)

    mono_rows, stats = build_silver_mono_from_raw_runs(
        candidates,
        raw_runs,
        split=args.split,
        min_votes=args.min_votes,
    )
    _write_jsonl(args.out, mono_rows)
    stats["input_sha256"] = {
        "candidates": sha256_file(args.train_candidates),
        "view1_raw_runs": sha256_file(args.raw_runs),
    }
    stats["output_sha256"] = sha256_file(args.out)
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
