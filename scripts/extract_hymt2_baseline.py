"""Extract original VLSP Hy-MT2 VI->EN translations aligned to public-test segments.

Reads the locked target segments (e.g. test_sample_120.jsonl), the raw VLSP
public-test CSV (Vietnamese column only), and the selected node translations from
the VLSP Hy-MT2 generation trace (`generation_trace.jsonl`). Produces:

- `public_test_120_hymt2_baseline.jsonl`: canonical bilingual JSONL preserving
  exact `segment_id` order and verbatim Vietnamese `text`.
- `public_test_120_hymt2_review_t22.csv`: UTF-8 BOM spreadsheet for T22 review.
- `extraction_audit.json`: SHA-256 hashes, coverage counts, disambiguation
  proofs, and integrity verification results.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

RULE_RE = re.compile(r"[-_]{3,}|\.{3,}|\|")
HYPHEN_SPACE_RE = re.compile(r"\s*-\s*")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def norm_strict(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def norm_loose(text: str) -> str:
    cleaned = RULE_RE.sub(" ", unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", cleaned).strip()


def norm_table(text: str) -> str:
    cleaned = RULE_RE.sub(" ", unicodedata.normalize("NFC", text))
    cleaned = HYPHEN_SPACE_RE.sub("-", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _ctx_text(value: object) -> str:
    if isinstance(value, dict):
        return str(value.get("text") or "")
    return str(value or "")


def build_char_map(text: str, mode: str) -> tuple[str, list[int], list[int]]:
    """Build a normalized string together with [raw_start, raw_end) per character."""
    if mode not in {"strict", "loose", "table"}:
        raise ValueError(f"Unknown normalization mode: {mode}")

    pieces: list[tuple[int, int, str]] = []
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(text[j]) != 0:
            j += 1
        nfc = unicodedata.normalize("NFC", text[i:j])
        for ch in nfc:
            pieces.append((i, j, ch))
        i = j

    if mode in {"loose", "table"}:
        chars = "".join(p[2] for p in pieces)
        masked = list(chars)
        for match in RULE_RE.finditer(chars):
            for idx in range(match.start(), match.end()):
                masked[idx] = " "
        pieces = [(pieces[k][0], pieces[k][1], masked[k]) for k in range(len(pieces))]

    out_chars: list[str] = []
    raw_starts: list[int] = []
    raw_ends: list[int] = []
    in_ws = True
    for a, b, ch in pieces:
        if ch.isspace():
            if not in_ws:
                out_chars.append(" ")
                raw_starts.append(a)
                raw_ends.append(b)
                in_ws = True
        else:
            out_chars.append(ch)
            raw_starts.append(a)
            raw_ends.append(b)
            in_ws = False

    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        raw_starts.pop()
        raw_ends.pop()

    if mode == "table":
        # Remove single spaces immediately adjacent to '-' while preserving raw offsets.
        t_chars: list[str] = []
        t_starts: list[int] = []
        t_ends: list[int] = []
        total = len(out_chars)
        for idx, ch in enumerate(out_chars):
            if ch == " ":
                prev_hyphen = bool(t_chars) and t_chars[-1] == "-"
                next_hyphen = idx + 1 < total and out_chars[idx + 1] == "-"
                if prev_hyphen or next_hyphen:
                    continue
            t_chars.append(ch)
            t_starts.append(raw_starts[idx])
            t_ends.append(raw_ends[idx])
        return "".join(t_chars), t_starts, t_ends

    return "".join(out_chars), raw_starts, raw_ends


def load_raw_vietnamese(csv_path: Path, sample_ids: set[str]) -> dict[str, str]:
    csv.field_size_limit(10_000_000)
    raw_vi: dict[str, str] = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "vietnamese_markdown"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path.name}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            sid = row["sample_id"]
            if sid in sample_ids:
                raw_vi[sid] = row["vietnamese_markdown"]
    absent = sorted(sample_ids.difference(raw_vi))
    if absent:
        raise ValueError(f"{csv_path.name}: missing sample_id(s): {', '.join(absent)}")
    return raw_vi


def load_selected_trace_nodes(
    trace_path: Path, raw_vi: dict[str, str]
) -> tuple[dict[str, list[dict]], str]:
    needed = set(raw_vi)
    doc_nodes: dict[str, list[dict]] = defaultdict(list)
    seen_nodes: dict[str, set[str]] = defaultdict(set)
    run_ids: set[str] = set()

    with trace_path.open(encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            did = rec.get("doc_id")
            if did not in needed or not rec.get("selected"):
                continue
            if rec.get("run_id"):
                run_ids.add(str(rec["run_id"]))
            node_ids = rec.get("node_ids") or []
            offsets = rec.get("source_offsets") or []
            segments = rec.get("segments") or {}
            if len(node_ids) != len(offsets):
                raise ValueError(
                    f"{trace_path.name}:{line_no}: node_ids/source_offsets length mismatch for {did}"
                )
            vi_doc = raw_vi[did]
            for nid, pair in zip(node_ids, offsets):
                if nid in seen_nodes[did]:
                    continue
                seen_nodes[did].add(nid)
                start, end = int(pair[0]), int(pair[1])
                vi_raw = vi_doc[start:end]
                tstart = start + len(vi_raw) - len(vi_raw.lstrip())
                tend = start + len(vi_raw.rstrip())
                en_text = segments.get(nid)
                if en_text is None:
                    raise ValueError(
                        f"{trace_path.name}:{line_no}: missing segment translation for {did}:{nid}"
                    )
                doc_nodes[did].append(
                    {
                        "nid": nid,
                        "start": start,
                        "end": end,
                        "tstart": tstart,
                        "tend": tend,
                        "vi_raw": vi_raw,
                        "vi_norm": norm_strict(vi_raw),
                        "en_raw": str(en_text),
                        "en_norm": norm_strict(str(en_text)),
                        "unit_id": rec.get("unit_id"),
                        "attempt": rec.get("attempt"),
                    }
                )

    for did in needed:
        doc_nodes[did].sort(key=lambda item: (item["tstart"], item["tend"], item["nid"]))
    run_id = sorted(run_ids)[0] if len(run_ids) == 1 else ",".join(sorted(run_ids))
    return doc_nodes, run_id


def _find_occurrences(
    needle: str, haystack: str, raw_starts: list[int], raw_ends: list[int]
) -> list[tuple[int, int]]:
    if not needle:
        return []
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        spans.append((raw_starts[idx], raw_ends[idx + len(needle) - 1]))
        pos = idx + 1
    return spans


def _disambiguate_span(
    candidates: list[tuple[int, int]],
    target: dict,
    raw_doc: str,
    prev_end: int,
    ctx_row: dict | None,
) -> tuple[tuple[int, int], dict]:
    filtered = [c for c in candidates if c[0] >= prev_end]
    if target.get("start", 0) > 0:
        non_zero = [c for c in filtered if c[0] > 0]
        if non_zero:
            filtered = non_zero
    if not filtered:
        raise ValueError(
            f"{target['segment_id']}: no candidate satisfies monotonic order >= {prev_end}"
        )
    if len(filtered) == 1:
        chosen = filtered[0]
        return chosen, {
            "candidate_count": len(candidates),
            "after_monotonic_filter": 1,
            "method": "monotonic_and_nonzero_filter",
            "chosen_span": list(chosen),
        }

    before = norm_strict(_ctx_text(ctx_row.get("before"))) if ctx_row else ""
    after = norm_strict(_ctx_text(ctx_row.get("after"))) if ctx_row else ""
    heading = norm_strict(str(target.get("heading") or ""))

    scored: list[tuple[int, int, int, tuple[int, int], dict]] = []
    for ra, rb in filtered:
        pre_win = norm_strict(raw_doc[max(0, ra - 3000) : ra])
        post_win = norm_strict(raw_doc[rb : min(len(raw_doc), rb + 1500)])
        score = 0
        signals = []
        if before:
            if pre_win.endswith(before):
                score += 20
                signals.append("before_exact_adjacent")
            elif before in pre_win[-len(before) - 120 :]:
                score += 5
                signals.append("before_nearby")
        if after:
            if post_win.startswith(after):
                score += 20
                signals.append("after_exact_adjacent")
            elif after in post_win[: len(after) + 120]:
                score += 5
                signals.append("after_nearby")
        if heading and heading in pre_win:
            score += 5
            signals.append("heading_in_preceding_window")
        # Prefer closest monotonic position to target['start'] as deterministic tie-breaker.
        dist = -abs(ra - int(target.get("start", 0)))
        scored.append((score, dist, -ra, (ra, rb), {"score": score, "signals": signals}))

    scored.sort(reverse=True)
    chosen = scored[0][3]
    top_score = scored[0][0]
    tied_top = sum(1 for item in scored if item[0] == top_score)
    return chosen, {
        "candidate_count": len(candidates),
        "after_monotonic_filter": len(filtered),
        "method": "context_heading_position",
        "top_score": top_score,
        "tied_at_top_score": tied_top,
        "signals": scored[0][4]["signals"],
        "chosen_span": list(chosen),
    }


def _assemble_translation(
    raw_doc: str, nodes: list[dict], ra: int, rb: int, target_text: str
) -> tuple[str, list[dict], str, str, str]:
    overlapping = [n for n in nodes if max(ra, n["tstart"]) < min(rb, n["tend"])]
    if not overlapping:
        raise ValueError(f"No selected trace nodes overlap raw span [{ra}, {rb})")

    if len(overlapping) == 1:
        node = overlapping[0]
        if node["tstart"] == ra and node["tend"] == rb:
            return node["en_norm"], overlapping, "exact_single_node", node["vi_norm"], ""
        if node["tstart"] <= ra and node["tend"] >= rb:
            prefix = norm_strict(raw_doc[node["tstart"] : ra])
            suffix = norm_strict(raw_doc[rb : node["tend"]])
            note_parts = []
            if prefix:
                note_parts.append(f"node Hy-MT2 có thêm tiền tố '{prefix}'")
            if suffix:
                note_parts.append(f"node Hy-MT2 có thêm hậu tố '{suffix}'")
            note = "; ".join(note_parts) or "đoạn mục tiêu nằm gọn trong 1 node Hy-MT2 rộng hơn"
            return (
                node["en_norm"],
                overlapping,
                "sub_of_single_node",
                node["vi_norm"],
                note,
            )

    parts: list[str] = []
    source_parts: list[str] = []
    cursor = ra
    for node in overlapping:
        ns = max(ra, node["tstart"])
        ne = min(rb, node["tend"])
        if ns > cursor:
            gap = RULE_RE.sub(" ", raw_doc[cursor:ns])
            if gap.strip():
                norm_gap = norm_strict(gap)
                parts.append(norm_gap)
                source_parts.append(norm_gap)
        if node["en_norm"]:
            parts.append(node["en_norm"])
        if node["vi_norm"]:
            source_parts.append(node["vi_norm"])
        cursor = max(cursor, ne)

    if cursor < rb:
        gap = RULE_RE.sub(" ", raw_doc[cursor:rb])
        if gap.strip():
            norm_gap = norm_strict(gap)
            parts.append(norm_gap)
            source_parts.append(norm_gap)

    assembled_en = norm_strict(" ".join(parts))
    assembled_vi = norm_strict(" ".join(source_parts))
    all_inside = all(n["tstart"] >= ra and n["tend"] <= rb for n in overlapping)
    align_type = "exact_multi_node" if all_inside else "partial_overlap_multi_node"
    note = ""
    if align_type == "exact_multi_node" and norm_table(assembled_vi) != norm_table(target_text):
        note = "ghép nhiều node theo thứ tự tài liệu gốc (khác biệt nhỏ về dấu phân cách/bảng)"
    elif align_type == "partial_overlap_multi_node":
        note = "một node Hy-MT2 ở biên rộng hơn đoạn mục tiêu"
    return assembled_en, overlapping, align_type, assembled_vi, note


def _format_entities(text: str, entities: list[dict]) -> str:
    if not entities:
        return ""
    items = []
    for ent in entities:
        span_text = ent.get("text")
        if span_text is None:
            span_text = text[int(ent["start"]) : int(ent["end"])]
        items.append(f"{ent['label']}:{span_text}")
    return " | ".join(items)


def extract_rows(
    targets: list[dict],
    raw_vi: dict[str, str],
    doc_nodes: dict[str, list[dict]],
    run_id: str,
    gold_by_id: dict[str, list[dict]] | None = None,
    pred_b_by_id: dict[str, list[dict]] | None = None,
    ctx_by_id: dict[str, dict] | None = None,
) -> tuple[list[dict], dict]:
    needed_docs = sorted({row["sample_id"] for row in targets})
    char_maps = {
        mode: {did: build_char_map(raw_vi[did], mode) for did in needed_docs}
        for mode in ("strict", "loose", "table")
    }

    prev_end_by_doc: dict[str, int] = defaultdict(int)
    rows: list[dict] = []
    disambiguations: list[dict] = []
    sub_nodes: list[dict] = []
    match_levels: Counter[str] = Counter()
    alignment_types: Counter[str] = Counter()

    for target in targets:
        seg_id = target["segment_id"]
        did = target["sample_id"]
        vi_text = target["text"]
        nodes = doc_nodes[did]
        t_strict = norm_strict(vi_text)
        ctx_row = ctx_by_id.get(seg_id) if ctx_by_id else None

        # Level 1: exact single-node match
        exact_nodes = [n for n in nodes if n["vi_norm"] == t_strict]
        if exact_nodes:
            candidates = [(n["tstart"], n["tend"]) for n in exact_nodes]
            match_level = "exact_node"
        else:
            candidates = _find_occurrences(t_strict, *char_maps["strict"][did])
            match_level = "strict_substring"
            if not candidates:
                candidates = _find_occurrences(norm_loose(vi_text), *char_maps["loose"][did])
                match_level = "loose_substring"
            if not candidates:
                candidates = _find_occurrences(norm_table(vi_text), *char_maps["table"][did])
                match_level = "table_substring"
        if not candidates:
            raise ValueError(f"{seg_id}: could not locate target text in raw VLSP document {did}")

        if len(candidates) == 1:
            ra, rb = candidates[0]
            if ra < prev_end_by_doc[did]:
                raise ValueError(
                    f"{seg_id}: unique match [{ra}, {rb}) violates monotonic order >= {prev_end_by_doc[did]}"
                )
        else:
            (ra, rb), proof = _disambiguate_span(
                candidates, target, raw_vi[did], prev_end_by_doc[did], ctx_row
            )
            disambiguations.append({"segment_id": seg_id, "match_level": match_level, **proof})

        prev_end_by_doc[did] = rb
        hy_en, matched_nodes, align_type, source_vi, align_note = _assemble_translation(
            raw_vi[did], nodes, ra, rb, vi_text
        )

        match_levels[match_level] += 1
        alignment_types[align_type] += 1
        if align_type == "sub_of_single_node":
            sub_nodes.append(
                {
                    "segment_id": seg_id,
                    "node_ids": [n["nid"] for n in matched_nodes],
                    "note": align_note,
                }
            )

        gold_ents = gold_by_id.get(seg_id, []) if gold_by_id is not None else []
        pred_b_ents = pred_b_by_id.get(seg_id, []) if pred_b_by_id is not None else []

        row = {
            "segment_id": seg_id,
            "sample_id": did,
            "domain": target["domain"],
            "section_id": target.get("section_id", ""),
            "heading": target.get("heading", ""),
            "kind": target.get("kind", ""),
            "start": target["start"],
            "end": target["end"],
            "text": vi_text,
            "hy_mt2_en": hy_en,
            "has_gold_entity": bool(gold_ents),
            "has_pred_b": bool(pred_b_ents),
            "in_t22_pool": bool(gold_ents) or bool(pred_b_ents),
            "gold_entities": [
                {
                    "start": int(e["start"]),
                    "end": int(e["end"]),
                    "label": e["label"],
                    "text": vi_text[int(e["start"]) : int(e["end"])],
                }
                for e in gold_ents
            ],
            "pred_b_entities": [
                {
                    "start": int(e["start"]),
                    "end": int(e["end"]),
                    "label": e["label"],
                    "text": e.get("text", vi_text[int(e["start"]) : int(e["end"])]),
                    "score": e.get("score"),
                }
                for e in pred_b_ents
            ],
            "alignment_type": align_type,
            "match_level": match_level,
            "source_node_ids": [n["nid"] for n in matched_nodes],
            "source_raw_span": [ra, rb],
            "source_node_vi": source_vi,
            "alignment_note": align_note,
            "source_run_id": run_id,
        }
        rows.append(row)

    stats = {
        "total_segments": len(rows),
        "match_levels": dict(sorted(match_levels.items())),
        "alignment_types": dict(sorted(alignment_types.items())),
        "disambiguated_duplicates": disambiguations,
        "sub_of_single_node_cases": sub_nodes,
    }
    return rows, stats


def verify_extraction(
    rows: list[dict],
    targets: list[dict],
    doc_nodes: dict[str, list[dict]],
    pred_en_dir: Path | None = None,
    gold_by_id: dict[str, list[dict]] | None = None,
    pred_b_by_id: dict[str, list[dict]] | None = None,
) -> list[str]:
    errors: list[str] = []
    expected_ids = [t["segment_id"] for t in targets]
    got_ids = [r.get("segment_id") for r in rows]

    if len(set(got_ids)) != len(got_ids):
        errors.append("duplicate segment_id found in extracted rows")
    if set(got_ids) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(got_ids))[:5]
        extra = sorted(set(got_ids) - set(expected_ids))[:5]
        errors.append(f"segment_id mismatch: missing={missing}, extra={extra}")
    elif got_ids != expected_ids:
        errors.append("segment_id order differs from targets")

    target_by_id = {t["segment_id"]: t for t in targets}
    nodes_by_doc_nid = {
        did: {n["nid"]: n for n in nlist} for did, nlist in doc_nodes.items()
    }
    md_cache: dict[str, str] = {}
    prev_end: dict[str, int] = defaultdict(lambda: -1)

    for row in rows:
        seg_id = row.get("segment_id")
        target = target_by_id.get(seg_id)
        if target is None:
            continue
        if row.get("sample_id") != target["sample_id"]:
            errors.append(f"{seg_id}: sample_id mismatch")
        if row.get("text") != target["text"]:
            errors.append(f"{seg_id}: Vietnamese text differs from target")
        hy_en = row.get("hy_mt2_en")
        if not isinstance(hy_en, str) or not hy_en.strip():
            errors.append(f"{seg_id}: empty hy_mt2_en translation")

        span = row.get("source_raw_span")
        if (
            not isinstance(span, list)
            or len(span) != 2
            or not all(isinstance(v, int) for v in span)
            or span[0] < 0
            or span[0] >= span[1]
        ):
            errors.append(f"{seg_id}: invalid source_raw_span {span!r}")
        else:
            did = target["sample_id"]
            if span[0] < prev_end[did]:
                errors.append(
                    f"{seg_id}: monotonic order violation {span[0]} < prev_end {prev_end[did]} in {did}"
                )
            prev_end[did] = span[1]

        node_ids = row.get("source_node_ids") or []
        if not node_ids:
            errors.append(f"{seg_id}: empty source_node_ids")
        else:
            did = target["sample_id"]
            doc_map = nodes_by_doc_nid.get(did, {})
            for nid in node_ids:
                node = doc_map.get(nid)
                if node is None:
                    errors.append(f"{seg_id}: node_id {nid} not found in selected trace for {did}")
                    continue
                if pred_en_dir is not None and node["en_raw"].strip():
                    if did not in md_cache:
                        cat, num = did.split("/", 1)
                        md_path = pred_en_dir / cat / f"{num}.md"
                        if not md_path.exists():
                            errors.append(f"{seg_id}: missing assembled markdown {md_path}")
                            md_cache[did] = ""
                        else:
                            md_cache[did] = md_path.read_text(encoding="utf-8")
                    if md_cache[did] and node["en_raw"].strip() not in md_cache[did]:
                        errors.append(
                            f"{seg_id}: node {nid} English output not found in assembled markdown for {did}"
                        )

    if gold_by_id is not None:
        gold_ids = {sid for sid, ents in gold_by_id.items() if ents}
        covered_gold = {
            r["segment_id"] for r in rows if r["segment_id"] in gold_ids and r.get("hy_mt2_en", "").strip()
        }
        if covered_gold != gold_ids:
            errors.append(
                f"gold coverage incomplete: {len(covered_gold)}/{len(gold_ids)}"
            )

    if pred_b_by_id is not None:
        pred_b_ids = {sid for sid, ents in pred_b_by_id.items() if ents}
        covered_b = {
            r["segment_id"] for r in rows if r["segment_id"] in pred_b_ids and r.get("hy_mt2_en", "").strip()
        }
        if covered_b != pred_b_ids:
            errors.append(
                f"config-B coverage incomplete: {len(covered_b)}/{len(pred_b_ids)}"
            )

    return errors


def write_outputs(
    out_dir: Path,
    rows: list[dict],
    audit: dict,
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "public_test_120_hymt2_baseline.jsonl"
    csv_path = out_dir / "public_test_120_hymt2_review_t22.csv"
    audit_path = out_dir / "extraction_audit.json"

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = [
        "segment_id",
        "sample_id",
        "domain",
        "has_gold_entity",
        "has_pred_b",
        "in_t22_pool",
        "gold_entities",
        "pred_b_entities",
        "text",
        "hy_mt2_en",
        "alignment_type",
        "alignment_note",
        "heading",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "segment_id": row["segment_id"],
                    "sample_id": row["sample_id"],
                    "domain": row["domain"],
                    "has_gold_entity": row["has_gold_entity"],
                    "has_pred_b": row["has_pred_b"],
                    "in_t22_pool": row["in_t22_pool"],
                    "gold_entities": _format_entities(row["text"], row["gold_entities"]),
                    "pred_b_entities": _format_entities(row["text"], row["pred_b_entities"]),
                    "text": row["text"],
                    "hy_mt2_en": row["hy_mt2_en"],
                    "alignment_type": row["alignment_type"],
                    "alignment_note": row["alignment_note"],
                    "heading": row["heading"],
                }
            )

    audit["output_hashes"] = {
        jsonl_path.name: sha256_file(jsonl_path),
        csv_path.name: sha256_file(csv_path),
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return jsonl_path, csv_path, audit_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, type=Path, help="test_sample_120.jsonl")
    parser.add_argument("--vlsp-csv", required=True, type=Path, help="VLSP en-vi-public_test.csv")
    parser.add_argument("--trace", required=True, type=Path, help="VLSP vi-en generation_trace.jsonl")
    parser.add_argument(
        "--pred-en-dir",
        type=Path,
        default=None,
        help="Optional predictions_public/en directory for markdown verbatim cross-check",
    )
    parser.add_argument("--gold", type=Path, default=None, help="test120_reviewed_labels.jsonl")
    parser.add_argument("--pred-b", type=Path, default=None, help="Config B predictions_b.jsonl")
    parser.add_argument("--context-audit", type=Path, default=None, help="context_audit.jsonl")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/public_test_120_hymt2_baseline"),
        help="Destination folder for bilingual outputs and audit JSON",
    )
    parser.add_argument("--model-label", default="HY-MT2-1.8B A1 merged (v1.2 batch8)", help="Model provenance label")
    parser.add_argument("--model-sha256", default="", help="Optional model weights SHA-256")
    args = parser.parse_args(argv)

    targets = read_jsonl(args.targets)
    sample_ids = {row["sample_id"] for row in targets}
    raw_vi = load_raw_vietnamese(args.vlsp_csv, sample_ids)
    doc_nodes, run_id = load_selected_trace_nodes(args.trace, raw_vi)

    gold_by_id = (
        {r["segment_id"]: r.get("entities", []) for r in read_jsonl(args.gold)}
        if args.gold is not None
        else None
    )
    pred_b_by_id = (
        {r["segment_id"]: r.get("entities", []) for r in read_jsonl(args.pred_b)}
        if args.pred_b is not None
        else None
    )
    ctx_by_id = (
        {r["segment_id"]: r for r in read_jsonl(args.context_audit)}
        if args.context_audit is not None
        else None
    )

    rows, stats = extract_rows(
        targets=targets,
        raw_vi=raw_vi,
        doc_nodes=doc_nodes,
        run_id=run_id,
        gold_by_id=gold_by_id,
        pred_b_by_id=pred_b_by_id,
        ctx_by_id=ctx_by_id,
    )

    errors = verify_extraction(
        rows=rows,
        targets=targets,
        doc_nodes=doc_nodes,
        pred_en_dir=args.pred_en_dir,
        gold_by_id=gold_by_id,
        pred_b_by_id=pred_b_by_id,
    )

    gold_pos = sum(1 for r in rows if r["has_gold_entity"])
    pred_b_pos = sum(1 for r in rows if r["has_pred_b"])
    union_pos = sum(1 for r in rows if r["in_t22_pool"])
    by_domain = {
        dom: {
            "total": sum(1 for r in rows if r["domain"] == dom),
            "with_gold_entity": sum(1 for r in rows if r["domain"] == dom and r["has_gold_entity"]),
            "with_pred_b": sum(1 for r in rows if r["domain"] == dom and r["has_pred_b"]),
            "in_t22_pool": sum(1 for r in rows if r["domain"] == dom and r["in_t22_pool"]),
        }
        for dom in sorted({r["domain"] for r in rows})
    }

    input_hashes = {
        args.targets.name: sha256_file(args.targets),
        args.vlsp_csv.name: sha256_file(args.vlsp_csv),
        args.trace.name: sha256_file(args.trace),
    }
    if args.gold is not None:
        input_hashes[args.gold.name] = sha256_file(args.gold)
    if args.pred_b is not None:
        input_hashes[args.pred_b.name] = sha256_file(args.pred_b)
    if args.context_audit is not None:
        input_hashes[args.context_audit.name] = sha256_file(args.context_audit)

    audit = {
        "passed": not errors,
        "errors": errors,
        "source_run_id": run_id,
        "model_label": args.model_label,
        "model_sha256": args.model_sha256,
        "md_cross_checked": args.pred_en_dir is not None,
        "coverage": {
            "total_targets": len(targets),
            "extracted_non_empty": sum(1 for r in rows if r["hy_mt2_en"].strip()),
            "with_gold_entity": gold_pos,
            "with_pred_b": pred_b_pos,
            "in_t22_pool_union": union_pos,
            "by_domain": by_domain,
        },
        "alignment": stats,
        "input_hashes": input_hashes,
    }

    jsonl_path, csv_path, audit_path = write_outputs(args.out_dir, rows, audit)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1

    print(
        f"OK: extracted {len(rows)}/{len(targets)} segments "
        f"(gold={gold_pos}, pred_b={pred_b_pos}, union={union_pos})"
    )
    print(f"  JSONL: {jsonl_path}")
    print(f"  CSV:   {csv_path}")
    print(f"  Audit: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
