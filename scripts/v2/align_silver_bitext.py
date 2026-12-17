"""Align the VLSP train documents behind the silver data with their human EN translation, sentence by sentence,
and write, for every silver entity, the EN sentence(s) aligned to the VI sentence that holds it.

Silver is read, never changed. Output in --out-dir:
  entity_bitext.jsonl   one row per silver entity: VI sentence, aligned EN text, bead score, old tier and teacher gloss
  alignment_stats.json  bead kinds and scores per document and overall

Needs sentence-transformers and a GPU for speed (LaBSE); numba makes the alignment of long documents fast.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

from legalner_zero.v2.bitext_align import align_document, alignment_stats
from legalner_zero.v2.gliner_training import verify_not_human_eval_split
from legalner_zero.v2.structure_v2 import segment_document_v2


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_labse(model_name: str, device: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    if device.startswith("cuda"):
        model.half()
    model.max_seq_length = 128

    def embed(texts: list[str]):
        return model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False)

    return embed


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--silver", nargs="+", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--model", default="sentence-transformers/LaBSE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    rows: list[dict] = []
    for path in args.silver:
        split_rows = _read_jsonl(path)
        verify_not_human_eval_split(path, split_rows)
        split = "dev" if "dev" in path.stem else "train"
        rows.extend({**row, "split": split} for row in split_rows)
    by_doc: dict[str, list[dict]] = {}
    for row in rows:
        by_doc.setdefault(row["sample_id"], []).append(row)

    embed = load_labse(args.model, args.device)
    csv.field_size_limit(2**31 - 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict] = []
    doc_stats: dict[str, dict] = {}
    started = time.time()
    with args.train_csv.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            sid = record["sample_id"]
            if sid not in by_doc:
                continue
            vi_doc, en_doc = record["vietnamese_markdown"], record["english_markdown"]
            seg_start = {
                s["segment_id"]: s["start"]
                for s in segment_document_v2(vi_doc, sample_id=sid, domain=record["category"], split="train_unlabeled")
            }
            aligned = align_document(vi_doc, en_doc, embed)
            doc_stats[sid] = {**alignment_stats(aligned.beads), "vi_units": len(aligned.vi_units),
                              "en_units": len(aligned.en_units)}
            for row in by_doc[sid]:
                base = seg_start[row["segment_id"]]
                if vi_doc[base : base + len(row["text"])] != row["text"]:
                    raise ValueError(f"{row['segment_id']} differs from its source document")
                for k, ent in enumerate(row["entities"]):
                    found = aligned.en_for_span(base + ent["start"], base + ent["end"])
                    vi_sentence = (
                        " ".join(aligned.vi_units[i].text for i in found[2]) if found else ""
                    )
                    out_rows.append({
                        "segment_id": row["segment_id"], "split": row["split"], "entity_index": k,
                        "vi": ent["text"], "label": ent["label"], "consensus_tier": ent["consensus_tier"],
                        "bilingual_matched": ent["bilingual_matched"], "teacher_gloss": ent.get("en_gloss", ""),
                        "vi_sentence": vi_sentence, "en_text": found[0] if found else "",
                        "bead_score": round(found[1], 4) if found else None,
                    })
            print(f"{len(doc_stats):4d}/{len(by_doc)} {sid} units {len(aligned.vi_units)}/{len(aligned.en_units)} "
                  f"mean {doc_stats[sid]['mean_score']:.3f} ({time.time() - started:.0f}s)", flush=True)
    missing = set(by_doc) - set(doc_stats)
    if missing:
        raise ValueError(f"{len(missing)} documents missing from {args.train_csv.name}")

    with (args.out_dir / "entity_bitext.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    kinds: Counter[str] = Counter()
    for stats in doc_stats.values():
        kinds.update(stats["kinds"])
    scores = [r["bead_score"] for r in out_rows if r["bead_score"] is not None]
    summary = {
        "documents": len(doc_stats),
        "bead_kinds": dict(kinds),
        "entities": len(out_rows),
        "entities_with_en_text": sum(1 for r in out_rows if r["en_text"]),
        "entity_bead_score_quantiles": {
            q: sorted(scores)[int(q * (len(scores) - 1))] for q in (0.05, 0.1, 0.25, 0.5)
        } if scores else {},
        "model": args.model,
        "seconds": round(time.time() - started, 1),
        "input_sha256": {p.name: _sha256(p) for p in args.silver},
        "per_document": doc_stats,
    }
    (args.out_dir / "alignment_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_document"}, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
