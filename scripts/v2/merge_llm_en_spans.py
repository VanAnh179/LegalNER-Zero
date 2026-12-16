"""Merge the Kaggle LLM answers (llm_en_spans.jsonl) into the entity rows and verify them like the NER finder.

Each row gets "llm" = {"status", "en", "reasons", "raw"}:
- status "found": the phrase occurs in the EN sentence and passes verify_pair;
- "rejected": it occurs but fails verify_pair (reasons say why);
- "none": the model said the EN sentence does not translate the entity;
- "not_in_text" / "unparsable": the answer cannot be used (counts as no phrase);
- "no_en_text": the entity had no aligned EN sentence, so the model was not asked.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from legalner_zero.v2.en_span_finder import parse_llm_answer, verify_pair  # noqa: E402


def merge(rows: list[dict], answers: dict[str, str]) -> list[dict]:
    out = []
    for row in rows:
        key = f"{row['segment_id']}#{row['entity_index']}"
        if not row.get("en_text", "").strip():
            result = {"status": "no_en_text", "en": "", "reasons": [], "raw": None}
        elif key not in answers:
            result = {"status": "missing_answer", "en": "", "reasons": [], "raw": None}
        else:
            phrase, status = parse_llm_answer(answers[key], row["en_text"])
            reasons = verify_pair(row["vi"], row["label"], phrase) if phrase else []
            if status == "found" and reasons:
                status = "rejected"
            result = {"status": status, "en": phrase or "", "reasons": reasons, "raw": answers[key]}
        out.append({**row, "llm": result})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="entity_bitext.jsonl")
    parser.add_argument("--answers", type=Path, required=True, help="llm_en_spans.jsonl from the Kaggle kernel")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.input.open(encoding="utf-8")]
    answers = {}
    for line in args.answers.open(encoding="utf-8"):
        item = json.loads(line)
        answers[item["key"]] = item["answer"]
    merged = merge(rows, answers)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(Counter(r["llm"]["status"] for r in merged))
    print(Counter(reason for r in merged for reason in r["llm"]["reasons"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
