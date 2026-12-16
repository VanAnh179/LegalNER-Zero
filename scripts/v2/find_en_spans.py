"""Find the EN phrase of each silver entity in its aligned human translation with the NER finder (M1 + LaBSE + rules).

Input: entity_bitext.jsonl from align_silver_bitext.py. Output: the same rows with an `ner` result
(status found/rejected/no_candidate/no_en_text, en phrase, similarity, reasons).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from legalner_zero.v2.bilingual_labels import length_mismatch
from legalner_zero.v2.en_span_finder import NerSpanFinder
from legalner_zero.v2.gliner_training import LABEL_STYLES


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_ner(model_dir: str, device: str, threshold: float):
    from gliner import GLiNER

    model = GLiNER.from_pretrained(model_dir, load_tokenizer=True).to(device)
    label_to_text = LABEL_STYLES["en_desc"]
    text_to_label = {v: k for k, v in label_to_text.items()}
    labels = list(label_to_text.values())

    def ner(text: str) -> list[dict]:
        ents = model.predict_entities(text, labels, threshold=threshold)
        return [{"start": e["start"], "end": e["end"], "text": e["text"], "label": text_to_label[e["label"]],
                 "score": float(e["score"])} for e in ents]

    return ner


def load_embed(model_name: str, device: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    if device.startswith("cuda"):
        model.half()

    def embed(texts: list[str]):
        return model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False)

    return embed


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ner-model", required=True, help="M1 checkpoint directory (best_model)")
    parser.add_argument("--ner-threshold", type=float, default=0.3, help="low: candidates are verified afterwards")
    parser.add_argument("--min-similarity", type=float, default=0.5)
    parser.add_argument("--labse", default="sentence-transformers/LaBSE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only-ids", type=Path, help="JSONL with segment_id and entity_index to restrict to")
    parser.add_argument("--contrast-glossary", nargs="*", type=Path, default=[],
                        help="glossaries whose VI names join the input entities as rivals (contrast check)")
    parser.add_argument("--no-contrast", action="store_true", help="rules only (the T50 v1 behaviour)")
    parser.add_argument("--length-check", action="store_true",
                        help="also reject phrases saying much more or less than the VI name (bilingual_labels)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.input)
    contrast = [] if args.no_contrast else [(r["vi"], r["label"]) for r in rows]
    if not args.no_contrast:
        for path in args.contrast_glossary:
            contrast += [(p["vi"], p["label"]) for p in _read_jsonl(path)]
    if args.only_ids:
        keep = {(r["segment_id"], r["entity_index"]) for r in _read_jsonl(args.only_ids)}
        rows = [r for r in rows if (r["segment_id"], r["entity_index"]) in keep]
    finder = NerSpanFinder(load_ner(args.ner_model, args.device, args.ner_threshold),
                           load_embed(args.labse, args.device), min_similarity=args.min_similarity,
                           contrast=contrast, extra_checks=[length_mismatch] if args.length_check else [])
    started = time.time()
    results = []
    batch = 64
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        results.extend(finder.find_many([(r["vi"], r["label"], r["en_text"]) for r in chunk]))
        print(f"{min(i + batch, len(rows))}/{len(rows)} ({time.time() - started:.0f}s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row, res in zip(rows, results):
            handle.write(json.dumps({**row, "ner": res.as_dict()}, ensure_ascii=False) + "\n")
    summary = {"entities": len(rows), "status": dict(Counter(r.status for r in results)),
               "reasons": dict(Counter(x for r in results for x in r.reasons)),
               "seconds": round(time.time() - started, 1)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
