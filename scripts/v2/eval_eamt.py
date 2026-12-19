"""Stage 3 EA-MT evaluation: M-ETA, EPR, DECR, COMET and COMET-QE (see legalner_zero.v2.eamt_eval).

Examples:

    # Reference-free, entity metrics only (no model download)
    python scripts/v2/eval_eamt.py --input data/v2/benchmarks/pap_ner_mt_200.jsonl --hyp-file system_a.jsonl \
        --glossary outputs/v2/t50_glossary_eamt/dynamic_glossary_clean.jsonl --out report_a.json

    # With COMET (needs ref) and COMET-QE
    python scripts/v2/eval_eamt.py --input test.jsonl --glossary ... --out report.json \
        --comet-model Unbabel/wmt22-comet-da --comet-qe-model Unbabel/wmt22-cometkiwi-da --gpus 1

--input holds the source segments (src or text, entities, optional ref and doc_id). The hypotheses come from the
`hyp` field of --input or from --hyp-file, one {"segment_id": ..., "hyp": ...} per line ("translation" also works).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from legalner_zero.v2.eamt_eval import CometScorer, TermMemory, evaluate, prepare_records


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_hyps(path: Path) -> dict[str, str]:
    hyps: dict[str, str] = {}
    for row in _read_jsonl(path):
        text = row.get("hyp", row.get("translation"))
        if text is None:
            raise ValueError(f"{path.name}: {row.get('segment_id')} has no 'hyp' or 'translation'")
        if row["segment_id"] in hyps:
            raise ValueError(f"{path.name}: duplicate segment_id {row['segment_id']}")
        hyps[str(row["segment_id"])] = text
    return hyps


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def summary_lines(report: dict) -> list[str]:
    def epr_line(name: str, key: str) -> str:
        part = report["epr"].get(key, {})
        return (f"{name} {_fmt(part.get('score'))}  ({part.get('preserved', 0)}/{part.get('checkable', 0)},"
                f" coverage {_fmt(part.get('coverage'))})")

    lines = [
        f"segments {report['segments']} | documents {report['documents']} | entities {report['entities']}",
        f"M-ETA  {_fmt(report['m_eta']['score'])}  ({report['m_eta']['correct']}/{report['m_eta']['evaluated']},"
        f" coverage {_fmt(report['m_eta']['coverage'])})",
        epr_line("EPR numbers (primary)  ", "kind:code"),
        epr_line(f"EPR names (secondary, {report.get('name_check', 'glossary')})", "kind:name"),
        f"DECR   strict {_fmt(report['decr']['strict'])} (primary, descriptive) | resolved"
        f" {_fmt(report['decr']['resolved'])}  ({report['decr']['groups_consistent']}/"
        f"{report['decr']['groups_evaluable']} groups)",
    ]
    if "comet" in report:
        lines.append(f"COMET  {_fmt(report['comet']['score'])}  ({report['comet']['segments']} segments with ref)")
    if "comet_qe" in report:
        lines.append(f"COMET-QE {_fmt(report['comet_qe']['score'])}  ({report['comet_qe']['segments']} segments)")
    lines.append(f"EA-MT score (harmonic mean of M-ETA and COMET) {_fmt(report['ea_mt_score'])}")
    return lines


def ner_locator(model_dir: str, *, threshold: float, labse: str, device: str, contrast=()):
    """Locate-and-verify for EPR names: M1 proposes EN spans sentence by sentence, LaBSE picks, rules verify, and the
    phrase must be closer to this VI name than to any rival in `contrast` ((vi, label) pairs)."""
    from find_en_spans import load_embed, load_ner

    from legalner_zero.v2.bitext_align import split_units
    from legalner_zero.v2.en_span_finder import NerSpanFinder

    ner = load_ner(model_dir, device, threshold)

    def ner_by_sentence(text: str) -> list[dict]:  # GLiNER truncates long inputs
        out = []
        for unit in split_units(text):
            for ent in ner(unit.text):
                out.append({**ent, "start": ent["start"] + unit.start, "end": ent["end"] + unit.start})
        return out

    finder = NerSpanFinder(ner_by_sentence, load_embed(labse, device), contrast=list(contrast))
    return lambda items: [r.as_dict() for r in finder.find_many(items)]


def main(argv: list[str] | None = None, *, comet_factory=CometScorer, locator_factory=ner_locator) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--hyp-file", type=Path)
    parser.add_argument("--glossary", type=Path, help="dynamic_glossary_clean.jsonl (term memory for EPR/DECR)")
    parser.add_argument("--acronym-rule", action="store_true",
                        help="T57: expand leading VI acronyms (UBND, TAND, TANDTC ...) and accept international ones (VCCI)")
    parser.add_argument("--comet-model", help="reference-based COMET checkpoint, e.g. Unbabel/wmt22-comet-da")
    parser.add_argument("--comet-qe-model", help="reference-free checkpoint, e.g. Unbabel/wmt22-cometkiwi-da")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--keep-segment-scores", action="store_true", help="write COMET segment scores too")
    parser.add_argument("--name-locator-model", help="M1 checkpoint: EPR names by locate-and-verify, glossary as shortcut")
    parser.add_argument("--ner-threshold", type=float, default=0.1)
    parser.add_argument("--labse", default="sentence-transformers/LaBSE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    hyps = read_hyps(args.hyp_file) if args.hyp_file else None
    records = prepare_records(_read_jsonl(args.input), hyps)
    memory = TermMemory.from_rows(_read_jsonl(args.glossary), acronym_rule=args.acronym_rule) if args.glossary else None
    comet = comet_factory(args.comet_model, batch_size=args.batch_size, gpus=args.gpus) if args.comet_model else None
    comet_qe = (
        comet_factory(args.comet_qe_model, batch_size=args.batch_size, gpus=args.gpus) if args.comet_qe_model else None
    )
    contrast = [(e["text"], e["label"]) for r in records for e in r["entities"]]
    if args.glossary:
        contrast += [(p["vi"], p["label"]) for p in _read_jsonl(args.glossary)]
    locator = (
        locator_factory(args.name_locator_model, threshold=args.ner_threshold, labse=args.labse, device=args.device,
                        contrast=contrast)
        if args.name_locator_model else None
    )
    report = evaluate(records, memory, comet_scorer=comet, comet_qe_scorer=comet_qe, locator=locator)
    if not args.keep_segment_scores:
        for key in ("comet", "comet_qe"):
            report.get(key, {}).pop("segment_scores", None)
    report["inputs"] = {
        "input": {"name": args.input.name, "sha256": _sha256(args.input)},
        **({"hyp_file": {"name": args.hyp_file.name, "sha256": _sha256(args.hyp_file)}} if args.hyp_file else {}),
        **({"glossary": {"name": args.glossary.name, "sha256": _sha256(args.glossary)}} if args.glossary else {}),
        "comet_model": args.comet_model,
        "comet_qe_model": args.comet_qe_model,
        "name_locator_model": args.name_locator_model,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(summary_lines(report)))
    return report


if __name__ == "__main__":
    main()
