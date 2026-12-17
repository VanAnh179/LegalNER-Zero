"""Score EN span finders (NER, LLM) against a gold sample of the human translation.

A prediction is the EN phrase a finder accepted (status "found"); anything else counts as "no phrase".
- exact: the phrase equals the gold phrase or an accepted variant (case, articles and edge punctuation ignored);
- partial: one contains the other (e.g. "2205/QD-TTg" vs "Decision No. 2205/QD-TTg");
- on gold None (the EN has no translation of the entity: misaligned sentence, title fused into "Minister of
  Justice"), the right answer is no phrase, and a phrase is a false positive.

Usage:
  python scripts/v2/score_en_spans.py --gold outputs/v2/t50_bitext/validation_120_gold.jsonl \
      --pred ner=outputs/v2/t50_bitext/entity_en_spans_ner_t0.3.jsonl:ner \
      --pred llm=outputs/v2/t50_bitext/entity_en_spans_llm.jsonl:llm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from legalner_zero.v2.en_span_finder import clean_en_span  # noqa: E402


def _norm(text: str) -> str:
    return clean_en_span(text).casefold().replace("’", "'")


def judge(pred: str | None, gold: str | None, alts: list[str]) -> str:
    """exact | partial | wrong | missed | correct_none | false_positive."""
    if gold is None:
        return "correct_none" if pred is None else "false_positive"
    if pred is None:
        return "missed"
    p, golds = _norm(pred), [_norm(g) for g in [gold, *alts]]
    if p in golds:
        return "exact"
    if any(p in g or g in p for g in golds):
        return "partial"
    return "wrong"


def score(gold_rows: list[dict], preds: dict[tuple[str, int], str | None], labels: dict[tuple[str, int], str]) -> dict:
    by_label: dict[str, dict[str, int]] = {}
    for row in gold_rows:
        key = (row["segment_id"], row["entity_index"])
        verdict = judge(preds.get(key), row["gold_en"], row.get("gold_alt", []))
        for group in ("ALL", labels[key]):
            by_label.setdefault(group, {}).setdefault(verdict, 0)
            by_label[group][verdict] += 1
    out = {}
    for group, c in by_label.items():
        has_gold = sum(c.get(k, 0) for k in ("exact", "partial", "wrong", "missed"))
        emitted = sum(c.get(k, 0) for k in ("exact", "partial", "wrong", "false_positive"))
        out[group] = {
            **c,
            "n": sum(c.values()),
            "recall_exact": round(c.get("exact", 0) / has_gold, 3) if has_gold else None,
            "recall_partial": round((c.get("exact", 0) + c.get("partial", 0)) / has_gold, 3) if has_gold else None,
            "precision_exact": round(c.get("exact", 0) / emitted, 3) if emitted else None,
            "precision_partial": round((c.get("exact", 0) + c.get("partial", 0)) / emitted, 3) if emitted else None,
        }
    return out


def load_preds(path: Path, field: str) -> tuple[dict, dict]:
    preds, labels = {}, {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        key = (row["segment_id"], row["entity_index"])
        result = row.get(field) or {}
        preds[key] = result.get("en") if result.get("status") == "found" else None
        labels[key] = row["label"]
    return preds, labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", action="append", required=True, help="name=path.jsonl:field")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    gold_rows = [json.loads(line) for line in args.gold.open(encoding="utf-8")]
    report = {}
    for spec in args.pred:
        name, rest = spec.split("=", 1)
        path, field = rest.rsplit(":", 1)
        preds, labels = load_preds(Path(path), field)
        report[name] = score(gold_rows, preds, labels)
        for group, s in sorted(report[name].items()):
            print(f"{name:<10} {group:<8} n={s['n']:<4} exact R={s['recall_exact']} P={s['precision_exact']}  "
                  f"partial R={s['recall_partial']} P={s['precision_partial']}  "
                  + " ".join(f"{k}={s.get(k, 0)}" for k in ("exact", "partial", "wrong", "missed", "correct_none",
                                                              "false_positive")))
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
