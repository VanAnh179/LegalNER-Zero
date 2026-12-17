"""Sanity check for EPR on names: score the human translation itself as the system output.

A correct translation should keep (almost) every entity, so EPR on the human reference should be close to 1. The
check uses the silver dev entities and their aligned human EN sentence (entity_bitext.jsonl), and compares:
- glossary_old: the T50 clean teacher glossary (dynamic_glossary_clean.jsonl), exact string lookup;
- glossary_new: the glossary rebuilt from the human translation, pairs seen in train documents only;
- locate: glossary_new as a shortcut + locate-and-verify (M1 + head candidates + LaBSE + verify_pair).
Only sentences whose alignment bead score is at least --min-bead are kept (a misaligned EN sentence does not
translate the entity, whatever the metric).

--mode reference: EPR should be close to 1. Two negative checks, where EPR should be close to 0 (one record per
CO_QUAN entity whose human phrase was located, --spans):
- swapped: the human phrase is replaced by the preferred EN of another body with the same head ("Ministry of
  Justice" -> "Ministry of Finance"), the rest of the sentence unchanged;
- shuffled: the EN sentence comes from another document.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from legalner_zero.v2.eamt_eval import TermMemory, evaluate  # noqa: E402
from legalner_zero.v2.en_span_finder import body_head_en  # noqa: E402
from legalner_zero.v2.guideline_verifier import _normalize_text  # noqa: E402


def build_records(rows: list[dict], split: str, min_bead: float) -> list[dict]:
    groups: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row.get("split") != split or not row.get("en_text", "").strip() or (row.get("bead_score") or 0) < min_bead:
            continue
        key = (row["segment_id"], row["vi_sentence"])
        rec = groups.setdefault(key, {"segment_id": row["segment_id"], "doc_id": row["segment_id"].split(":")[0],
                                      "src": row["vi_sentence"], "hyp": row["en_text"], "entities": []})
        rec["entities"].append({"text": row["vi"], "label": row["label"], "en_refs": []})
    return list(groups.values())


def negative_records(rows: list[dict], spans: dict, glossary: list[dict], split: str, min_bead: float,
                     mode: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    preferred = [p for p in glossary if p.get("preferred") and p["label"] == "CO_QUAN" and p["en_kind"] == "translation"]
    pool = [r for r in rows if r.get("en_text", "").strip()]
    out = []
    for row in rows:
        key = (row["segment_id"], row["entity_index"])
        if (row.get("split") != split or row["label"] != "CO_QUAN" or (row.get("bead_score") or 0) < min_bead
                or key not in spans):
            continue
        span = spans[key]
        if mode == "swapped":
            head = body_head_en(row["vi"])
            vi_norm = _normalize_text(row["vi"])
            choices = [p["en"] for p in preferred if _normalize_text(p["vi"]) != vi_norm
                       and p["en"].casefold() != span.casefold() and span.casefold() not in p["en"].casefold()
                       and (head is None or re.search(rf"\b(?:{head})", p["en"].casefold()))]
            if not choices:
                continue
            k = row["en_text"].find(span)
            hyp = row["en_text"][:k] + rng.choice(choices) + row["en_text"][k + len(span):]
        else:
            doc = row["segment_id"].split(":")[0]
            other = rng.choice([r for r in pool if r["segment_id"].split(":")[0] != doc])
            hyp = other["en_text"]
        out.append({"segment_id": f"{row['segment_id']}#{row['entity_index']}", "doc_id": f"{key}", "src": row["vi_sentence"],
                    "hyp": hyp, "entities": [{"text": row["vi"], "label": row["label"], "en_refs": []}]})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entities", type=Path, required=True, help="entity_bitext.jsonl")
    parser.add_argument("--old-glossary", type=Path, required=True)
    parser.add_argument("--new-glossary", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--min-bead", type=float, default=0.8)
    parser.add_argument("--ner-model", help="M1 checkpoint; without it the locate variant is skipped")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("reference", "swapped", "shuffled"), default="reference")
    parser.add_argument("--spans", type=Path, help="entity_en_spans.jsonl (combined field), for the negative modes")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in args.entities.open(encoding="utf-8")]
    new_rows = [json.loads(line) for line in args.new_glossary.open(encoding="utf-8")]
    if args.mode == "reference":
        records = build_records(rows, args.split, args.min_bead)
    else:
        spans = {}
        for line in args.spans.open(encoding="utf-8"):
            r = json.loads(line)
            if r["combined"]["status"] == "found" and r["combined"]["en"] in r["en_text"]:
                spans[(r["segment_id"], r["entity_index"])] = r["combined"]["en"]
        records = negative_records(rows, spans, new_rows, args.split, args.min_bead, args.mode, args.seed)
    old = TermMemory.from_rows(json.loads(line) for line in args.old_glossary.open(encoding="utf-8"))
    new = TermMemory.from_rows(p for p in new_rows if "train" in p.get("splits", []))

    variants = {"glossary_old": (old, None), "glossary_new": (new, None)}
    if args.ner_model:
        from eval_eamt import ner_locator

        contrast = [(r["vi"], r["label"]) for r in rows] + [(p["vi"], p["label"]) for p in new_rows]
        variants["locate"] = (new, ner_locator(args.ner_model, threshold=0.1, labse="sentence-transformers/LaBSE",
                                               device=args.device, contrast=contrast))
    report = {"mode": args.mode, "split": args.split, "min_bead": args.min_bead, "segments": len(records),
              "entities": sum(len(r["entities"]) for r in records), "variants": {}}
    for name, (memory, locator) in variants.items():
        res = evaluate(records, memory, locator=locator)
        report["variants"][name] = {
            "epr_code": res["primary"]["epr_code"], "epr_code_coverage": res["primary"]["epr_code_coverage"],
            "epr_name": res["primary"]["epr_name"], "epr_name_coverage": res["primary"]["epr_name_coverage"],
            "name_counts": {k: res["epr"]["kind:name"][k] for k in ("preserved", "checkable", "entities")},
            "by_source": {k: v for k, v in res["epr"].items() if k.startswith("source:")},
            "decr_strict": res["decr"]["strict"], "decr_groups": res["decr"]["groups_evaluable"],
        }
        v = report["variants"][name]
        print(f"{name:<13} EPR names {v['epr_name']} ({v['name_counts']['preserved']}/{v['name_counts']['checkable']}"
              f" of {v['name_counts']['entities']}, coverage {v['epr_name_coverage']})  EPR numbers {v['epr_code']}"
              f"  DECR strict {v['decr_strict']} ({v['decr_groups']} groups)")
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
