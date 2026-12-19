"""T57 (ii): attach high-agreement en_refs (M-ETA) and human reference units to the 1,403 VLSP public test segments.

The bilingual labels (T50, build_bilingual_labels.py) align the human VLSP translation into beads and pair every VI
entity with its EN phrase. This script maps them onto the MT segments (public_test_segments, 9 documents):

* en_refs: only pairs whose status is in the high-agreement group (default both, vi2en, relinked = position
  re-aligned, known_pair). en2vi-only pairs are dropped because their VI span is often cut short (decision 17/12).
  A bead entity is attached to a segment when the bead overlaps the segment in raw-document offsets and the entity
  text occurs in the segment text. Each occurrence keeps its own offsets, so eval_eamt can check them.
* reference units: connected groups of segments and beads that overlap in raw offsets. A unit's reference is the
  human EN text of its beads; its hypothesis is the concatenation of its segments' outputs (T65 builds it). Beads
  were only stored around entity-bearing passages, so segments that overlap no bead have no reference.
  A unit is `clean` when its beads cover >= --min-cover of its segments' raw span and its segments cover the same
  share of the beads (otherwise the reference holds text the segments do not have, or the reverse) and every bead
  scores >= --min-bead-score (runs of drifted 2-1 beads score 0.30-0.58 on public test) and every bead is 1-1 or
  part of a joined drift pair (a lone 1-2 or 2-1 bead was misaligned in 4 of 6 sampled units). A 1-2 bead next
  to a 2-1 bead is joined into one unit (sentence moved across the bead boundary). Only clean units should feed
  reference-based scores (COMET, BLEU, chrF++).

Outputs (--out-dir):
  vlsp_1403_eamt_refs.jsonl   one row per segment: src, doc_id, unit_id, entities (offsets in src, en_refs, status)
  vlsp_ref_units.jsonl        one row per unit with a reference: unit_id, doc_id, segment_ids, bead ids, ref
  vlsp_eamt_refs.stats.json   counts and coverage
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_STATUSES = ("both", "vi2en", "relinked", "known_pair")


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def find_all(haystack: str, needle: str) -> list[int]:
    out, start = [], 0
    while needle:
        i = haystack.find(needle, start)
        if i < 0:
            return out
        out.append(i)
        start = i + 1
    return out


def merged(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def covered_len(intervals: list[tuple[int, int]]) -> int:
    return sum(b - a for a, b in merged(intervals))


def overlap_len(xs: list[tuple[int, int]], ys: list[tuple[int, int]]) -> int:
    return sum(max(0, min(b, d) - max(a, c)) for a, b in merged(xs) for c, d in merged(ys))


def build(segments: list[dict], beads: list[dict], statuses: tuple[str, ...],
          min_cover: float = 0.95, min_bead_score: float = 0.6) -> tuple[list[dict], list[dict], dict]:
    keep = set(statuses)
    docs = sorted({s["sample_id"] for s in segments})
    beads_by_doc: dict[str, list[dict]] = defaultdict(list)
    for b in beads:
        if b["split"] == "public_test" and b["sample_id"] in docs and not b.get("excluded") and not b.get("en_untranslated"):
            beads_by_doc[b["sample_id"]].append(b)

    counts: Counter = Counter()
    rows: list[dict] = []
    units: list[dict] = []
    for doc in docs:
        segs = sorted((s for s in segments if s["sample_id"] == doc), key=lambda s: s["source_raw_span"][0])
        bds = sorted(beads_by_doc[doc], key=lambda b: int(b["vi_start"]))
        # connected components over raw offsets. A 1-2 bead directly followed by a 2-1 bead (or the reverse) means
        # the aligner moved one sentence across the bead boundary: the pair is joined into one unit (3:3), which is
        # right wherever the boundary fell (e.g. Thu_tuc_to_tung/209 beads 12-13).
        drift_end: dict[int, int] = {}
        drift_ids: set[int] = set()
        by_id = {int(b["bead"]): b for b in bds}
        for bid, b in by_id.items():
            nxt = by_id.get(bid + 1)
            if nxt is not None and {b["kind"], nxt["kind"]} == {"1-2", "2-1"}:
                drift_end[bid] = int(nxt["vi_start"]) + 1
                drift_ids |= {bid, bid + 1}
                counts["drift_pairs_joined"] += 1
        items = [("s", s["source_raw_span"][0], s["source_raw_span"][1], s) for s in segs]
        items += [("b", int(b["vi_start"]), max(int(b["vi_end"]), drift_end.get(int(b["bead"]), 0)), b) for b in bds]
        items.sort(key=lambda x: (x[1], x[2]))
        groups, cur, end = [], [], -1
        for it in items:
            if cur and it[1] >= end:
                groups.append(cur)
                cur = []
            cur.append(it)
            end = max(end, it[2]) if len(cur) > 1 else it[2]
        if cur:
            groups.append(cur)
        seg_unit: dict[str, str] = {}
        for k, grp in enumerate(groups):
            gs = [x[3] for x in grp if x[0] == "s"]
            gb = [x[3] for x in grp if x[0] == "b"]
            unit_id = f"{doc}#U{k:04d}"
            for s in gs:
                seg_unit[s["segment_id"]] = unit_id if gb else ""
            if gs and gb:
                s_iv = [tuple(s["source_raw_span"]) for s in gs]
                b_iv = [(int(b["vi_start"]), int(b["vi_end"])) for b in gb]
                inter = overlap_len(s_iv, b_iv)
                seg_cover = inter / max(1, covered_len(s_iv))
                bead_cover = inter / max(1, covered_len(b_iv))
                min_score = min(float(b["score"]) for b in gb)
                # 2-1 / 1-2 beads outside a joined drift pair were misaligned in 4 of 6 sampled units: not clean
                one_to_one = all(b["kind"] == "1-1" or int(b["bead"]) in drift_ids for b in gb)
                clean = (seg_cover >= min_cover and bead_cover >= min_cover and min_score >= min_bead_score
                         and one_to_one)
                units.append({
                    "unit_id": unit_id, "doc_id": doc,
                    "segment_ids": [s["segment_id"] for s in gs],
                    "beads": [b["bead"] for b in gb],
                    "bead_kinds": [b["kind"] for b in gb],
                    "min_bead_score": round(min_score, 4),
                    "seg_cover": round(seg_cover, 4), "bead_cover": round(bead_cover, 4), "clean": clean,
                    "src": " ".join(s["text"] for s in gs),
                    "ref": " ".join(norm_ws(b["en_text"]) for b in gb),
                })
                counts["units_with_ref"] += 1
                counts["segments_in_units"] += len(gs)
                counts["clean_units"] += clean
                counts["segments_in_clean_units"] += len(gs) if clean else 0
            elif gs:
                counts["segments_without_ref"] += len(gs)

        for s in segs:
            span = tuple(s["source_raw_span"])
            text = s["text"]
            ents: dict[tuple[int, int, str], dict] = {}
            for b in bds:
                if not overlaps(span, (int(b["vi_start"]), int(b["vi_end"]))):
                    continue
                refs: dict[int, list[tuple[str, str]]] = defaultdict(list)
                for p in b["pairs"]:
                    counts[f"pairs_seen:{p['status']}"] += 1
                    if p["status"] in keep:
                        refs[p["vi"]].append((p["en_text"], p["status"]))
                for idx, e in enumerate(b["vi_entities"]):
                    if "doc_start" in e and not (span[0] <= e["doc_start"] and e["doc_end"] <= span[1]):
                        continue  # this occurrence lies in another segment covered by the same bead
                    surface = norm_ws(e["text"])
                    for pos in find_all(text, surface):
                        key = (pos, pos + len(surface), e["label"])
                        ent = ents.setdefault(key, {"start": key[0], "end": key[1], "label": key[2], "text": surface,
                                                    "en_refs": [], "pair_status": []})
                        for en, st in refs.get(idx, []):
                            if en not in ent["en_refs"]:
                                ent["en_refs"].append(en)
                                ent["pair_status"].append(st)
            entities = sorted(ents.values(), key=lambda e: (e["start"], e["end"], e["label"]))
            counts["entities"] += len(entities)
            counts["entities_with_refs"] += sum(1 for e in entities if e["en_refs"])
            rows.append({
                "segment_id": s["segment_id"], "doc_id": doc, "domain": s["domain"], "src": text,
                "unit_id": seg_unit.get(s["segment_id"], ""), "entities": entities,
            })
    stats = {
        "statuses": list(statuses), "documents": len(docs), "segments": len(rows), **dict(sorted(counts.items())),
        "ref_coverage_entities": round(counts["entities_with_refs"] / counts["entities"], 4) if counts["entities"] else None,
        "segments_with_ref_unit": counts["segments_in_units"],
    }
    return rows, units, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--segments", type=Path, required=True,
                        help="vlsp_public_test_1403_hymt2_baseline.jsonl (segments with source_raw_span)")
    parser.add_argument("--beads", type=Path, required=True, help="bilingual_labels/beads.jsonl.gz")
    parser.add_argument("--statuses", default=",".join(DEFAULT_STATUSES))
    parser.add_argument("--min-cover", type=float, default=0.95,
                        help="a unit is clean when its beads cover this share of its segments' raw span and back")
    parser.add_argument("--min-bead-score", type=float, default=0.6,
                        help="a clean unit also needs every bead's alignment score (T50) at or above this")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    segments = read_jsonl(args.segments)
    beads = read_jsonl(args.beads)
    rows, units, stats = build(segments, beads, tuple(s for s in args.statuses.split(",") if s), args.min_cover,
                                 args.min_bead_score)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("vlsp_1403_eamt_refs.jsonl", rows), ("vlsp_ref_units.jsonl", units)):
        with (args.out_dir / name).open("w", encoding="utf-8", newline="\n") as fh:
            for r in data:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.out_dir / "vlsp_eamt_refs.stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                                           encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
