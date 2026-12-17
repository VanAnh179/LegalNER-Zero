"""Build the label-free Gate 2 eval inputs (Tier A dev40 + test120, Tier B PAP_NER, Tier C IntLawNER).

Gold entities are dropped from every file. Tier A rows get heading/before/after for the context ablation. The
printed manifest gives the SHA-256 that configs/v2/locked_eval_g2.json locks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from legalner_zero.v2.locked_eval import (
    build_tier_a_rows,
    check_subset,
    check_unique_ids,
    read_jsonl,
    sha256_file,
    strip_gold,
    write_jsonl,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-segments", required=True, type=Path, help="dev_sample_40.jsonl")
    parser.add_argument("--dev-context", required=True, type=Path, help="context_audit.jsonl of the dev40 A/B run")
    parser.add_argument("--test-segments", required=True, type=Path, help="test_sample_120.jsonl")
    parser.add_argument("--test-context", required=True, type=Path, help="context_audit.jsonl of the test120 A/B run")
    parser.add_argument("--pap-full", required=True, type=Path)
    parser.add_argument("--pap-2000", required=True, type=Path)
    parser.add_argument("--pap-mt200", required=True, type=Path)
    parser.add_argument("--intlawner", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    outputs = {
        "tier_a_dev40.jsonl": build_tier_a_rows(read_jsonl(args.dev_segments), read_jsonl(args.dev_context)),
        "tier_a_test120.jsonl": build_tier_a_rows(read_jsonl(args.test_segments), read_jsonl(args.test_context)),
        "tier_b_pap_ner_test_full.jsonl": strip_gold(read_jsonl(args.pap_full)),
        "tier_b_pap_ner_test_2000.jsonl": strip_gold(read_jsonl(args.pap_2000)),
        "tier_b_pap_ner_mt_200.jsonl": strip_gold(read_jsonl(args.pap_mt200)),
        "tier_c_intlawner_test.jsonl": strip_gold(read_jsonl(args.intlawner)),
    }
    for name, rows in outputs.items():
        check_unique_ids(rows, name)
    full = outputs["tier_b_pap_ner_test_full.jsonl"]
    check_subset(outputs["tier_b_pap_ner_test_2000.jsonl"], full, "pap_ner_test_2000")
    check_subset(outputs["tier_b_pap_ner_mt_200.jsonl"], full, "pap_ner_mt_200")

    sources = {
        "dev_segments": args.dev_segments,
        "dev_context": args.dev_context,
        "test_segments": args.test_segments,
        "test_context": args.test_context,
        "pap_full": args.pap_full,
        "pap_2000": args.pap_2000,
        "pap_mt200": args.pap_mt200,
        "intlawner": args.intlawner,
    }
    manifest = {
        "sources": {key: {"file": path.name, "sha256": sha256_file(path)} for key, path in sources.items()},
        "outputs": {},
    }
    for name, rows in outputs.items():
        path = args.out_dir / name
        write_jsonl(path, rows)
        manifest["outputs"][name] = {
            "rows": len(rows),
            "sha256": sha256_file(path),
            "with_heading": sum(bool(r.get("heading", "").strip()) for r in rows),
            "with_before": sum(bool(r.get("before")) for r in rows),
            "with_after": sum(bool(r.get("after")) for r in rows),
        }
    (args.out_dir / "inputs_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
