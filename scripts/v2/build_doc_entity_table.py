"""Build Document Entity Tables (T61) for 9 VLSP public test documents (1,403 segments) and pap_ner_mt_200.

Links document-local abbreviations <-> full entity names (via explicit parenthetical definitions and Vietnamese
legal initialism matching) and locks ONE consistent English translation per canonical entity per document from
dynamic_glossary_clean.jsonl (365 pairs, T50).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata

from legalner_zero.v2.locked_eval import read_jsonl, sha256_file, write_jsonl, write_sha256sums

PAREN_ACRONYM_RE = re.compile(
    r"([A-ZĐÀ-Ỹ][^\n()]{4,90}?)\s*\(\s*(?:sau đây gọi (?:tắt )?là\s+)?[\"“']?([A-ZĐ]{2,10})[\"”']?\s*\)"
)
DOC_CODE_RE = re.compile(
    r"\b\d{1,4}(?:/\d{4})?[/-][A-ZĐ]{1,6}(?:[/-][A-ZĐa-zđ0-9]{1,8})+\b"
)

STANDARD_VI_ACRONYMS: dict[str, tuple[str, ...]] = {
    "UBND": ("ủy ban nhân dân",),
    "HĐND": ("hội đồng nhân dân",),
    "TAND": ("tòa án nhân dân",),
    "TANDTC": ("tòa án nhân dân tối cao",),
    "VKSND": ("viện kiểm sát nhân dân",),
    "VKSNDTC": ("viện kiểm sát nhân dân tối cao",),
    "QH": ("quốc hội",),
    "CP": ("chính phủ",),
    "BTC": ("bộ tài chính",),
    "BTP": ("bộ tư pháp",),
    "BCA": ("bộ công an",),
    "BQP": ("bộ quốc phòng",),
    "BYT": ("bộ y tế",),
    "BXD": ("bộ xây dựng",),
    "BTNMT": ("bộ tài nguyên và môi trường",),
    "BNNPTNT": ("bộ nông nghiệp và phát triển nông thôn",),
    "BLDS": ("bộ luật dân sự",),
    "BLTTDS": ("bộ luật tố tụng dân sự",),
    "BLHS": ("bộ luật hình sự",),
    "BLTTHS": ("bộ luật tố tụng hình sự",),
    "LĐĐ": ("luật đất đai",),
    "TTHC": ("thủ tục hành chính",),
    "NHNN": ("ngân hàng nhà nước",),
}


_VI_TONE_NORMALIZATIONS: tuple[tuple[str, str], ...] = (
    ("oà", "òa"),
    ("oá", "óa"),
    ("oả", "ỏa"),
    ("oã", "õa"),
    ("oạ", "ọa"),
    ("oè", "òe"),
    ("oé", "óe"),
    ("oẻ", "ỏe"),
    ("oẽ", "õe"),
    ("oẹ", "ọe"),
    ("uỳ", "ùy"),
    ("uý", "úy"),
    ("uỷ", "ủy"),
    ("uỹ", "ũy"),
    ("uỵ", "ụy"),
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:)])")
_SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"(\()\s+")


def _norm_key(text: str) -> str:
    s = " ".join(unicodedata.normalize("NFC", text).strip().split()).casefold()
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _SPACE_AFTER_OPEN_PAREN_RE.sub(r"\1", s)
    for old, new in _VI_TONE_NORMALIZATIONS:
        s = s.replace(old, new)
    return s


def _expand_leading_acronym(norm_vi: str) -> list[str]:
    """Expand a leading standard Vietnamese legal acronym, e.g. 'ubnd cấp tỉnh' -> 'ủy ban nhân dân cấp tỉnh'."""
    parts = norm_vi.split(" ", 1)
    head = parts[0].upper()
    if head not in STANDARD_VI_ACRONYMS:
        return []
    rest = parts[1] if len(parts) > 1 else ""
    out: list[str] = []
    for full in STANDARD_VI_ACRONYMS[head]:
        out.append(f"{full} {rest}".strip() if rest else full)
    return out


def _initialism(phrase: str) -> str:
    words = [w for w in re.findall(r"[A-Za-zÀ-ỹĐđ]+", unicodedata.normalize("NFC", phrase)) if w.casefold() not in {"và", "của", "về"}]
    return "".join(w[0].upper() for w in words)


def load_clean_glossary(path: Path) -> dict[tuple[str, str], dict]:
    """Load dynamic_glossary_clean.jsonl and pick ONE deterministic preferred EN entry per (norm_vi, label)."""
    rows = read_jsonl(path)
    candidates: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        label = row["label"]
        keys = {_norm_key(row["vi"])}
        for v in row.get("vi_variants", []):
            keys.add(_norm_key(v))
        for k in keys:
            candidates[(k, label)].append(row)

    locked: dict[tuple[str, str], dict] = {}
    for key, items in candidates.items():
        # Prefer explicit `preferred=True`, then `en_kind == "translation"`, then highest frequency, then alphabetical.
        items_sorted = sorted(
            items,
            key=lambda x: (
                0 if x.get("preferred") else 1,
                0 if x.get("en_kind") == "translation" else 1,
                -int(x.get("frequency", 0)),
                str(x.get("en", "")),
            ),
        )
        locked[key] = items_sorted[0]
    return locked


def _extract_doc_acronyms(doc_rows: list[dict]) -> dict[str, str]:
    """Extract explicit `Full Name (ACRONYM)` definitions from all segments in a document."""
    found: dict[str, str] = {}
    for r in doc_rows:
        for m in PAREN_ACRONYM_RE.finditer(r.get("text", "")):
            full_cand = " ".join(m.group(1).strip().split())
            acr = m.group(2).strip().upper()
            # Keep when initials reasonably overlap the acronym.
            init = _initialism(full_cand)
            if len(acr) >= 2 and (init.endswith(acr) or init == acr or acr in STANDARD_VI_ACRONYMS):
                found.setdefault(acr, full_cand)
    return found


def build_document_entity_table(
    pred_rows: list[dict],
    glossary: dict[tuple[str, str], dict],
    *,
    doc_id_field: str = "sample_id",
) -> tuple[list[dict], dict]:
    """Build document-level entity tables linking acronyms <-> full names and locking 1 EN translation per entity."""
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in pred_rows:
        doc_id = str(r.get(doc_id_field) or r["segment_id"].split(":")[0])
        by_doc[doc_id].append(r)

    table_rows: list[dict] = []
    docs_summary: dict[str, dict] = {}
    total_mentions = 0
    total_glossary_locked = 0
    total_acronym_links = 0

    for doc_id in sorted(by_doc):
        doc_rows = by_doc[doc_id]
        explicit_acronyms = _extract_doc_acronyms(doc_rows)

        # Group mentions inside document by (norm_vi, label).
        groups: dict[tuple[str, str], dict] = {}
        for r in doc_rows:
            sid = r["segment_id"]
            for ent in r.get("entities", []):
                surf = " ".join(unicodedata.normalize("NFC", ent["text"]).strip().split())
                if not surf:
                    continue
                lab = ent["label"]
                nk = _norm_key(surf)
                g = groups.setdefault(
                    (nk, lab),
                    {"surface_counts": Counter(), "segment_ids": [], "seen_sids": set()},
                )
                g["surface_counts"][surf] += 1
                if sid not in g["seen_sids"]:
                    g["seen_sids"].add(sid)
                    g["segment_ids"].append(sid)
                total_mentions += 1

        # Identify full-name candidates present in this document for acronym linking.
        doc_full_by_label: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for (nk, lab), g in groups.items():
            canon_surf = g["surface_counts"].most_common(1)[0][0]
            if not re.fullmatch(r"[A-ZĐ]{2,10}", canon_surf):
                doc_full_by_label[lab].append((nk, canon_surf))

        # Resolve acronyms -> full_name within the same document (both standalone and leading-acronym forms).
        acronym_to_target: dict[tuple[str, str], tuple[str, str]] = {}
        for (nk, lab), g in list(groups.items()):
            surf = g["surface_counts"].most_common(1)[0][0]
            upper_surf = surf.upper()
            target_key = None
            if re.fullmatch(r"[A-ZĐ]{2,10}", upper_surf):
                # 1) Explicit parenthetical definition in this document
                if upper_surf in explicit_acronyms:
                    exp_nk = _norm_key(explicit_acronyms[upper_surf])
                    for cand_nk, _ in doc_full_by_label[lab]:
                        if cand_nk == exp_nk or exp_nk.endswith(cand_nk) or cand_nk.endswith(exp_nk):
                            target_key = (cand_nk, lab)
                            break
                # 2) Standard Vietnamese legal acronym matching a full entity in this document
                if target_key is None and upper_surf in STANDARD_VI_ACRONYMS:
                    prefixes = STANDARD_VI_ACRONYMS[upper_surf]
                    for cand_nk, _ in doc_full_by_label[lab]:
                        if any(cand_nk == p or cand_nk.startswith(p + " ") for p in prefixes):
                            target_key = (cand_nk, lab)
                            break
                # 3) Exact initialism match with a full entity in this document
                if target_key is None:
                    for cand_nk, cand_surf in doc_full_by_label[lab]:
                        if _initialism(cand_surf) == upper_surf:
                            target_key = (cand_nk, lab)
                            break
            else:
                # 4) Leading standard acronym with modifier (e.g. 'ubnd cấp tỉnh' -> 'ủy ban nhân dân cấp tỉnh')
                for expanded in _expand_leading_acronym(nk):
                    if (expanded, lab) in groups and (expanded, lab) != (nk, lab):
                        target_key = (expanded, lab)
                        break
            if target_key is not None and target_key != (nk, lab):
                acronym_to_target[(nk, lab)] = target_key

        # Merge linked acronyms into their canonical full entity inside this document.
        merged_groups: dict[tuple[str, str], dict] = {}
        for key, g in groups.items():
            target = acronym_to_target.get(key, key)
            dest = merged_groups.setdefault(
                target,
                {"surface_counts": Counter(), "segment_ids": [], "seen_sids": set(), "linked_acronyms": set()},
            )
            dest["surface_counts"].update(g["surface_counts"])
            for sid in g["segment_ids"]:
                if sid not in dest["seen_sids"]:
                    dest["seen_sids"].add(sid)
                    dest["segment_ids"].append(sid)
            if key != target:
                dest["linked_acronyms"].add(g["surface_counts"].most_common(1)[0][0])
                total_acronym_links += 1

        # Also record explicit parenthetical acronym aliases discovered in text even if the short form wasn't tagged separately.
        for acr, full_cand in explicit_acronyms.items():
            exp_nk = _norm_key(full_cand)
            for (cand_nk, lab), dest in merged_groups.items():
                if cand_nk == exp_nk or exp_nk.endswith(cand_nk):
                    dest["linked_acronyms"].add(acr)

        doc_gl_hits = 0
        doc_entries = 0
        for (nk, lab), g in sorted(merged_groups.items(), key=lambda kv: (-sum(kv[1]["surface_counts"].values()), kv[0])):
            # Choose canonical non-acronym display surface if available.
            non_acr = [(s, c) for s, c in g["surface_counts"].most_common() if not re.fullmatch(r"[A-ZĐ]{2,10}", s)]
            canonical_vi = non_acr[0][0] if non_acr else g["surface_counts"].most_common(1)[0][0]
            total_cnt = sum(g["surface_counts"].values())

            gl_entry = glossary.get((nk, lab))
            match_source = "unmatched"
            locked_en = ""
            gl_freq = 0

            if gl_entry is not None:
                locked_en = gl_entry["en"]
                gl_freq = int(gl_entry.get("frequency", 0))
                match_source = "glossary_exact"
                doc_gl_hits += 1
                total_glossary_locked += 1
            elif lab == "CO_QUAN" and _expand_leading_acronym(nk):
                for exp_key in _expand_leading_acronym(nk):
                    if (exp_key, lab) in glossary:
                        gl_entry = glossary[(exp_key, lab)]
                        locked_en = gl_entry["en"]
                        gl_freq = int(gl_entry.get("frequency", 0))
                        match_source = "glossary_via_standard_acronym"
                        doc_gl_hits += 1
                        total_glossary_locked += 1
                        break
            elif lab == "VAN_BAN":
                m_code = DOC_CODE_RE.search(canonical_vi)
                if m_code:
                    locked_en = m_code.group(0)
                    match_source = "code_anchor"

            table_rows.append(
                {
                    "doc_id": doc_id,
                    "canonical_vi": canonical_vi,
                    "label": lab,
                    "count": total_cnt,
                    "variants": sorted(g["surface_counts"].keys()),
                    "linked_acronyms": sorted(g["linked_acronyms"]),
                    "locked_en": locked_en,
                    "match_source": match_source,
                    "glossary_frequency": gl_freq,
                    "segment_ids": g["segment_ids"],
                }
            )
            doc_entries += 1

        docs_summary[doc_id] = {
            "segments": len(doc_rows),
            "canonical_entities": doc_entries,
            "glossary_locked": doc_gl_hits,
            "glossary_coverage": round(doc_gl_hits / doc_entries, 4) if doc_entries else 0.0,
        }

    summary = {
        "documents": len(by_doc),
        "segments_total": len(pred_rows),
        "mentions_total": total_mentions,
        "canonical_entities_total": len(table_rows),
        "glossary_locked_entities": total_glossary_locked,
        "glossary_coverage_rate": round(total_glossary_locked / len(table_rows), 4) if table_rows else 0.0,
        "acronym_links_merged": total_acronym_links,
        "code_anchor_entities": sum(1 for r in table_rows if r["match_source"] == "code_anchor"),
        "per_document": docs_summary,
    }
    return table_rows, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vlsp-ner", required=True, type=Path, help="M1-full predictions JSONL for 1,403 VLSP public test segments")
    parser.add_argument("--pap-mt200-ner", required=True, type=Path, help="Locked M1 predictions JSONL for pap_ner_mt_200")
    parser.add_argument("--glossary", required=True, type=Path, help="dynamic_glossary_clean.jsonl (365 pairs)")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    glossary = load_clean_glossary(args.glossary)
    vlsp_rows = read_jsonl(args.vlsp_ner)
    pap_rows = read_jsonl(args.pap_mt200_ner)

    vlsp_table, vlsp_sum = build_document_entity_table(vlsp_rows, glossary, doc_id_field="sample_id")
    pap_table, pap_sum = build_document_entity_table(pap_rows, glossary, doc_id_field="procedure_id")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "vlsp_9docs_doc_entity_table.jsonl", vlsp_table)
    write_jsonl(args.out_dir / "pap_ner_mt_200_doc_entity_table.jsonl", pap_table)

    summary = {
        "inputs": {
            "vlsp_ner": {"file": args.vlsp_ner.name, "sha256": sha256_file(args.vlsp_ner)},
            "pap_mt200_ner": {"file": args.pap_mt200_ner.name, "sha256": sha256_file(args.pap_mt200_ner)},
            "glossary": {"file": args.glossary.name, "sha256": sha256_file(args.glossary), "unique_keys": len(glossary)},
        },
        "vlsp_9docs": vlsp_sum,
        "pap_ner_mt_200": pap_sum,
    }
    (args.out_dir / "doc_entity_table_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
