"""Bilingual entity labels for the whole VLSP data, both directions, without silver.

Splits:
- train (en-vi-train.csv): bitext; passages listed in alignment_review.jsonl are marked `excluded` (not for training);
- public_test (en-vi-public_test.csv): bitext, `eval_only` (the human eval sets dev40/test120 come from it: never train
  on these labels);
- private_test (private_test_input.csv): source text only (VI or EN), so entities on one side only.

Steps: sentence units -> LaBSE sentence alignment -> M1 NER on every VI and EN unit (all spans >= --cand-threshold kept
as candidates; spans >= tau are entities) -> VI->EN (NerSpanFinder) and EN->VI (ViSpanFinder) per bead, with the
checks and the contrast check -> merge both directions -> relink_bead: copies of a repeated name paired by position,
and train pairs accepted often enough (--known-min-*) joining a bead's unmatched names.

Outputs in --out-dir:
  beads.jsonl               one line per bead holding an entity (train and public_test), offsets relative to the bead
                            text plus vi_start/en_start of the bead in its document
  private_test_entities.jsonl
  pairs_unique.jsonl        train pairs (not excluded) grouped by (VI, EN, label), with counts and an example
  stats.json
Run with --limit-docs to try a few documents locally.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import time

from legalner_zero.v2.bilingual_labels import (
    ViSpanFinder,
    chunk_text,
    collapsed_offsets,
    en_generic_plural,
    length_mismatch,
    looks_vietnamese,
    one_name_per_span,
    known_pairs,
    merge_bead,
    overlaps,
    passage_ranges,
    relink_bead,
    round_trip,
    summarize,
)
from legalner_zero.v2.bitext_align import align, alignment_stats, split_units
from legalner_zero.v2.bilingual_labels import en_content_key
from legalner_zero.v2.en_span_finder import NerSpanFinder, SpanResult, clean_en_span, content_key, fused_title_body
from legalner_zero.v2.guideline_verifier import _normalize_text

from legalner_zero.v2.gliner_training import LABEL_STYLES

LABEL_TEXT = dict(LABEL_STYLES["en_desc"])  # M1 was trained with this label style
TEXT_LABEL = {v: k for k, v in LABEL_TEXT.items()}
START = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - START:7.0f}s] {msg}", flush=True)


def read_csv(path: Path) -> list[dict]:
    csv.field_size_limit(2**31 - 1)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_documents(args) -> list[dict]:
    docs: list[dict] = []
    review: dict[str, list[dict]] = defaultdict(list)
    if args.review:
        for line in args.review.open(encoding="utf-8"):
            if line.strip():
                item = json.loads(line)
                review[item["sample_id"]].append(item)
    for split, path in (("train", args.train_csv), ("public_test", args.public_csv)):
        if not path:
            continue
        rows = read_csv(path)
        if args.limit_docs or args.ids:
            rows = [r for k, r in enumerate(rows) if (args.limit_docs and k < args.limit_docs) or r["sample_id"] in args.ids]
        for r in rows:
            vi, en = r["vietnamese_markdown"], r["english_markdown"]
            items = review.get(r["sample_id"], []) if split == "train" else []
            docs.append({"split": split, "sample_id": r["sample_id"], "category": r["category"], "vi": vi, "en": en,
                         "excl_vi": passage_ranges(vi, [i["vietnamese"] for i in items]),
                         "excl_en": passage_ranges(en, [i["english"] for i in items]),
                         "review_items": len(items)})
    if args.private_csv:
        rows = read_csv(args.private_csv)
        if args.limit_docs or args.ids:
            rows = [r for k, r in enumerate(rows) if (args.limit_docs and k < args.limit_docs) or r["sample_id"] in args.ids]
        for r in rows:
            docs.append({"split": "private_test", "sample_id": r["sample_id"], "category": r.get("category", ""),
                         "source_language": r["source_language"], "text": r["source_markdown"]})
    return docs


class CachedEmbedder:
    """LaBSE with de-duplication and a cache (names and candidates repeat a lot)."""

    def __init__(self, model_name: str, device: str, batch_size: int = 256):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.model = SentenceTransformer(model_name, device=device)
        if device.startswith("cuda"):
            self.model.half()
        self.model.max_seq_length = 128
        self.batch_size = batch_size
        self.cache: dict[str, object] = {}

    def __call__(self, texts: list[str]):
        todo = list({t for t in texts if t not in self.cache})
        if todo:
            todo.sort(key=len)
            vecs = self.model.encode(todo, batch_size=self.batch_size, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False).astype(self.np.float32)
            for t, v in zip(todo, vecs):
                self.cache[t] = v
        if not texts:
            return self.np.zeros((0, 768), dtype=self.np.float32)
        return self.np.stack([self.cache[t] for t in texts])

    def drop_cache(self) -> None:
        self.cache.clear()


def run_ner(model, texts: list[str], threshold: float, batch_size: int) -> dict[str, list[dict]]:
    """NER on unique texts (long ones in windows); returns text -> spans with offsets in that text."""
    pieces: list[tuple[str, int, str]] = []
    for text in set(texts):
        for offset, piece in chunk_text(text):
            pieces.append((text, offset, piece))
    pieces.sort(key=lambda p: len(p[2]))
    out: dict[str, list[dict]] = {t: [] for t in set(texts)}
    step = batch_size * 64
    for i in range(0, len(pieces), step):
        chunk = pieces[i : i + step]
        preds = model.inference([p[2] for p in chunk], list(LABEL_TEXT.values()), threshold=threshold,
                                batch_size=batch_size)
        for (text, offset, _), spans in zip(chunk, preds):
            for s in spans:
                out[text].append({"start": s["start"] + offset, "end": s["end"] + offset, "text": s["text"],
                                  "label": TEXT_LABEL[s["label"]], "score": round(float(s["score"]), 4)})
        log(f"NER {min(i + step, len(pieces))}/{len(pieces)} pieces")
    return out


class BeadLayout:
    """Text of a bead = its units' (whitespace-collapsed) texts joined by one space; maps bead offsets to the document."""

    def __init__(self, document: str, units, idxs: tuple[int, ...]):
        self.document, self.units, self.idxs = document, units, idxs
        self.offsets, pos = [], 0
        for k in idxs:
            self.offsets.append(pos)
            pos += len(units[k].text) + 1
        self.text = " ".join(units[k].text for k in idxs)
        self._maps: dict[int, list[int]] = {}

    def spans(self, unit_spans: dict[str, list[dict]]) -> list[dict]:
        out = []
        for off, k in zip(self.offsets, self.idxs):
            for s in unit_spans.get(self.units[k].text, []):
                out.append({**s, "start": s["start"] + off, "end": s["end"] + off})
        return out

    def _doc(self, pos: int) -> int:
        n = max(i for i, off in enumerate(self.offsets) if off <= pos)
        k = self.idxs[n]
        if k not in self._maps:
            u = self.units[k]
            self._maps[k] = collapsed_offsets(self.document, u.start, u.end)
        cmap = self._maps[k]
        return cmap[min(pos - self.offsets[n], len(cmap) - 1)]

    def doc_span(self, start: int, end: int) -> tuple[int, int]:
        """Document [start, end) of a bead span (character end-1 mapped, plus one)."""
        return self._doc(start), self._doc(max(start, end - 1)) + 1

def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument("--review", type=Path, help="alignment_review.jsonl (passages excluded from training)")
    parser.add_argument("--public-csv", type=Path)
    parser.add_argument("--private-csv", type=Path)
    parser.add_argument("--ner-model", required=True)
    parser.add_argument("--labse", default="sentence-transformers/LaBSE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tau-co-quan", type=float, default=0.60, help="T48 lock for M1-full")
    parser.add_argument("--tau-van-ban", type=float, default=0.45, help="T48 lock for M1-full")
    parser.add_argument("--cand-threshold", type=float, default=0.1)
    parser.add_argument("--ner-batch", type=int, default=16)
    parser.add_argument("--mutual-min-bead", type=float, default=0.7,
                        help="bead score from which two contrast-only rejections that pick each other count as a pair")
    parser.add_argument("--known-min-count", type=int, default=5,
                        help="relink: train pairs seen this often join a bead's unmatched names (0: off)")
    parser.add_argument("--known-min-docs", type=int, default=3)
    parser.add_argument("--known-min-both", type=int, default=1)
    parser.add_argument("--limit-docs", type=int, default=0, help="first N documents of each split (trial runs)")
    parser.add_argument("--ids", nargs="*", default=[], help="also keep these sample_ids (trial runs)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    tau = {"CO_QUAN": args.tau_co_quan, "VAN_BAN": args.tau_van_ban}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {"args": {k: str(v) for k, v in vars(args).items()}, "seconds": {}}

    docs = load_documents(args)
    bitext = [d for d in docs if d["split"] != "private_test"]
    private = [d for d in docs if d["split"] == "private_test"]
    stats["documents"] = dict(Counter(d["split"] for d in docs))
    stats["review_passages_found"] = {"vi": sum(len(d["excl_vi"]) for d in bitext),
                                      "en": sum(len(d["excl_en"]) for d in bitext),
                                      "listed": sum(d["review_items"] for d in bitext)}
    log(f"documents {stats['documents']} review passages {stats['review_passages_found']}")

    # 1. units and alignment
    t0 = time.time()
    for d in bitext:
        d["vi_units"], d["en_units"] = split_units(d["vi"]), split_units(d["en"])
    for d in private:
        d["units"] = split_units(d["text"])
    embed = CachedEmbedder(args.labse, args.device)
    all_units = [u.text for d in bitext for u in d["vi_units"] + d["en_units"]]
    log(f"embedding {len(set(all_units))} unique units")
    embed(all_units)  # one pass, de-duplicated; documents below read the cache
    kinds: Counter = Counter()
    for n, d in enumerate(bitext, 1):
        vi_emb = embed([u.text for u in d["vi_units"]])
        en_emb = embed([u.text for u in d["en_units"]])
        d["beads"] = align(vi_emb, en_emb)
        kinds.update(alignment_stats(d["beads"])["kinds"])
        if n % 100 == 0 or n == len(bitext):
            log(f"aligned {n}/{len(bitext)}")
    embed.drop_cache()  # sentence vectors are not needed again
    stats["bead_kinds"] = dict(kinds)
    stats["seconds"]["align"] = round(time.time() - t0)

    # 2. NER on every unit, both sides
    t0 = time.time()
    from gliner import GLiNER

    model = GLiNER.from_pretrained(args.ner_model, load_tokenizer=True).to(args.device)
    model.eval()
    unit_texts = all_units + [u.text for d in private for u in d["units"]]
    unit_spans = run_ner(model, unit_texts, args.cand_threshold, args.ner_batch)
    del model
    stats["seconds"]["ner"] = round(time.time() - t0)

    # 3. beads, entities, candidates
    t0 = time.time()
    beads: list[dict] = []
    layouts: list[tuple[BeadLayout | None, BeadLayout | None]] = []
    cache_en: dict[str, list[dict]] = {}
    cache_vi: dict[str, list[dict]] = {}
    for d in bitext:
        for b_idx, b in enumerate(d["beads"]):
            rec = {"split": d["split"], "sample_id": d["sample_id"], "category": d["category"], "bead": b_idx,
                   "kind": f"{len(b.vi)}-{len(b.en)}", "score": round(b.score, 4),
                   "eval_only": d["split"] == "public_test"}
            vi_lay = BeadLayout(d["vi"], d["vi_units"], b.vi) if b.vi else None
            en_lay = BeadLayout(d["en"], d["en_units"], b.en) if b.en else None
            vi_spans = vi_lay.spans(unit_spans) if vi_lay else []
            en_spans = en_lay.spans(unit_spans) if en_lay else []
            vi_ents = [s for s in vi_spans if s["score"] >= tau[s["label"]]]
            en_ents = [s for s in en_spans if s["score"] >= tau[s["label"]]]
            if en_lay and looks_vietnamese(en_lay.text):
                rec["en_untranslated"] = True  # Vietnamese in the English column: nothing to pair, no EN labels
                en_ents = []
            if not vi_ents and not en_ents:
                continue
            if vi_lay:
                rec.update(vi_start=d["vi_units"][b.vi[0]].start, vi_end=d["vi_units"][b.vi[-1]].end)
            if en_lay:
                rec.update(en_start=d["en_units"][b.en[0]].start, en_end=d["en_units"][b.en[-1]].end)
            rec["excluded"] = bool((vi_lay and overlaps(rec["vi_start"], rec["vi_end"], d["excl_vi"]))
                                   or (en_lay and overlaps(rec["en_start"], rec["en_end"], d["excl_en"])))
            rec.update(vi_text=vi_lay.text if vi_lay else "", en_text=en_lay.text if en_lay else "",
                       _vi_ents=vi_ents, _en_ents=en_ents)
            if vi_lay:
                cache_vi[vi_lay.text] = vi_spans
            if en_lay:
                cache_en[en_lay.text] = en_spans
            beads.append(rec)
            layouts.append((vi_lay, en_lay))
    log(f"beads with entities {len(beads)}")

    vi_names = [(e["text"], e["label"]) for r in beads for e in r["_vi_ents"]]
    en_names = [(e["text"], e["label"]) for r in beads for e in r["_en_ents"]]
    vi2en_finder = NerSpanFinder(lambda t: cache_en.get(t, []), embed, contrast=vi_names,
                                 extra_checks=[length_mismatch, en_generic_plural])
    en2vi_finder = ViSpanFinder(lambda t: cache_vi.get(t, []), embed, contrast=en_names)

    def run_direction(finder, reverse, side: str, own_text: str, other_text: str, name: str) -> None:
        items, where = [], []
        for r_idx, r in enumerate(beads):
            if r["excluded"]:
                continue
            other = "" if other_text == "en_text" and r.get("en_untranslated") else r[other_text]
            for e_idx, e in enumerate(r[side]):
                items.append((e["text"], e["label"], other))
                where.append((r_idx, e_idx))
        results: list[SpanResult] = []
        step = 4000
        for i in range(0, len(items), step):
            results.extend(finder.find_many(items[i : i + step]))
            log(f"{name} {min(i + step, len(items))}/{len(items)}")
        queries = [(*items[k], beads[r_idx][own_text], beads[r_idx][side][e_idx]["start"],
                    beads[r_idx][side][e_idx]["end"]) for k, (r_idx, e_idx) in enumerate(where)]
        other_side = "_en_ents" if side == "_vi_ents" else "_vi_ents"
        anchors = [[(o["start"], o["end"]) for o in beads[r_idx][other_side]]
                   if beads[r_idx]["score"] >= args.mutual_min_bead else [] for r_idx, _ in where]
        accepted = round_trip(queries, results, reverse, mutual_anchors=anchors)
        stats.setdefault("round_trip_accepted", {})[name] = dict(Counter(accepted.values()))
        log(f"{name} round trip accepted {dict(Counter(accepted.values()))}")
        by_bead: dict[int, list[int]] = defaultdict(list)
        for k, (r_idx, _) in enumerate(where):
            by_bead[r_idx].append(k)
        key_fn = content_key if side == "_vi_ents" else en_content_key
        taken = 0
        for ks in by_bead.values():
            sub = [results[k] for k in ks]
            taken += one_name_per_span([items[k][0] for k in ks], sub, key_fn)
            for k, res in zip(ks, sub):
                if res.status == "rejected" and results[k].status == "found":
                    accepted.pop(k, None)
                results[k] = res
        stats.setdefault("span_taken", {})[name] = taken
        log(f"{name} one name per span: {taken} rejected")
        for k, ((r_idx, e_idx), res) in enumerate(zip(where, results)):
            beads[r_idx].setdefault(f"_{name}", {})[e_idx] = res
            if k in accepted:
                beads[r_idx][side][e_idx]["round_trip"] = accepted[k]

    run_direction(vi2en_finder, en2vi_finder, "_vi_ents", "vi_text", "en_text", "vi2en")
    run_direction(en2vi_finder, vi2en_finder, "_en_ents", "en_text", "vi_text", "en2vi")
    stats["seconds"]["match"] = round(time.time() - t0)

    # 4. merge and write
    records = []
    for r_idx, r in enumerate(beads):
        vi_ents, en_ents = r.pop("_vi_ents"), r.pop("_en_ents")
        vi2en_map, en2vi_map = r.pop("_vi2en", {}), r.pop("_en2vi", {})
        if r["excluded"]:
            merged = {"vi": [{**e, "source": "ner", "status": "excluded", "links": []} for e in vi_ents],
                      "en": [{**e, "source": "ner", "status": "excluded", "links": []} for e in en_ents],
                      "pairs": []}
        else:
            vi2en = [vi2en_map.get(i, SpanResult("no_en_text")) for i in range(len(vi_ents))]
            en2vi = [en2vi_map.get(j, SpanResult("no_en_text")) for j in range(len(en_ents))]
            merged = merge_bead(vi_ents, en_ents, vi2en, en2vi)
        for e in merged["vi"]:  # "Bộ trưởng Bộ Tư pháp" -> "Minister of Justice": the body is named by a title
            m = e.get("match") or {}
            if e["status"] == "unmatched" and m.get("en") and fused_title_body(e["text"], m["en"]):
                e["status"], e["fused_title_en"] = "fused_title", m["en"]
        for e in merged["en"]:
            m = e.get("match") or {}
            if e["status"] == "unmatched" and m.get("en") and fused_title_body(m["en"], e["text"]):
                e["status"], e["fused_title_vi"] = "fused_title", m["en"]
        for p in merged["pairs"]:
            vi_e, en_e = merged["vi"][p["vi"]], merged["en"][p["en"]]
            kinds = sorted({k for k in (vi_e.get("round_trip"), en_e.get("round_trip")) if k})
            if kinds:
                p["round_trip"] = kinds
            p["vi_text"], p["en_text"], p["label"] = vi_e["text"], clean_en_span(en_e["text"]), vi_e["label"]
        for side, lay in zip(("vi", "en"), layouts[r_idx]):
            for e in merged[side]:
                e["doc_start"], e["doc_end"] = lay.doc_span(e["start"], e["end"]) if lay else (None, None)
        r.update(vi_entities=merged["vi"], en_entities=merged["en"], pairs=merged["pairs"])
        records.append(r)

    # 4b. repeated names paired by position, plus train pairs accepted often enough (relink_bead)
    first_pairs, first_status, _ = summarize(records)
    known = (known_pairs(first_pairs, args.known_min_count, args.known_min_docs, args.known_min_both)
             if args.known_min_count > 0 else {})
    changed = changed_beads = 0
    for r_idx, r in enumerate(records):
        lays = dict(zip(("vi", "en"), layouts[r_idx]))
        n = relink_bead(r, known, lambda side, a, b, lays=lays: lays[side].doc_span(a, b) if lays[side] else (None, None))
        changed += n
        changed_beads += bool(n)
    stats["relink"] = {"known_vi_names": len(known), "known_pairs": sum(map(len, known.values())),
                       "min_count": args.known_min_count, "min_docs": args.known_min_docs,
                       "min_both": args.known_min_both, "links_changed": changed, "beads_changed": changed_beads}
    stats["first_pass"] = {"pairs_by_status": {" | ".join(k): v for k, v in sorted(first_status.items())},
                           "unique_train_pairs": len(first_pairs)}
    log(f"relink: {stats['relink']}")
    unique, status_counts, entity_counts = summarize(records)
    with (args.out_dir / "beads.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "pairs_unique.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for agg in unique:
            fh.write(json.dumps(agg, ensure_ascii=False) + "\n")

    # 5. private test: one side only
    with (args.out_dir / "private_test_entities.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for d in private:
            ents = []
            for u in d["units"]:
                cmap = None
                for s in unit_spans.get(u.text, []):
                    if s["score"] >= tau[s["label"]]:
                        cmap = cmap or collapsed_offsets(d["text"], u.start, u.end)
                        ents.append({**s, "start": cmap[s["start"]], "end": cmap[s["end"] - 1] + 1})
            for e in ents:
                entity_counts[("private_test", d["source_language"], e["label"], "ner", "one_side")] += 1
            fh.write(json.dumps({"sample_id": d["sample_id"], "source_language": d["source_language"],
                                 "entities": ents}, ensure_ascii=False) + "\n")

    stats["pairs_by_status"] = {" | ".join(k): v for k, v in sorted(status_counts.items())}
    stats["entities"] = {" | ".join(k): v for k, v in sorted(entity_counts.items())}
    stats["unique_train_pairs"] = len(unique)
    stats["seconds"]["total"] = round(time.time() - START)
    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log("done")
    return stats


if __name__ == "__main__":
    main()
