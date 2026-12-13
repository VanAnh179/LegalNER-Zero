"""Zero-leakage VLSP silver candidate preparation and external legal benchmark mappers (PAP_NER, IntLawNER)."""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import random
import re

# High-signal Vietnamese legal markers used only to stratify unlabeled VLSP train segments.
ENTITY_SIGNAL_RE = re.compile(
    r"\b(?:Bộ|Ủy\s+ban|Chính\s+phủ|Thủ\s+tướng|Quốc\s+hội|Tòa\s+án|Viện\s+kiểm\s+sát|"
    r"Tổng\s+cục|Cục|Sở|Ngân\s+hàng|Luật|Bộ\s+luật|Nghị\s+định|Thông\s+tư|Quyết\s+định|"
    r"Nghị\s+quyết|Chỉ\s+thị|Công\s+ước|Hiệp\s+định)\b|\d+/\d{2,4}/[A-ZĐ]+",
)

PAP_NER_LABEL_MAP = {
    "CQ": "CO_QUAN",
    "VBPL": "VAN_BAN",
}

INTLAWNER_DEFAULT_LABEL_MAP = {
    "ORG": "CO_QUAN",
    "ORGANIZATION": "CO_QUAN",
    "INSTITUTION": "CO_QUAN",
    "COURT": "CO_QUAN",
    "TREATY": "VAN_BAN",
    "INSTRUMENT": "VAN_BAN",
    "STATUTE": "VAN_BAN",
    "LAW": "VAN_BAN",
    # Real IntLawNER (Geo14/IntLawNER) labels. IL_PROVISION (article/paragraph references) and
    # IL_CASE_CITATION (judgments) are excluded by the VAN_BAN guideline; IL_SOFT_LAW and
    # IL_COURT_INSTR are non-normative / procedural and are left unmapped pending review.
    "IL_TREATY": "VAN_BAN",
    "IL_DOMESTIC_LAW": "VAN_BAN",
    "IL_RESOLUTION": "VAN_BAN",
}


def normalize_for_dedup(text: str) -> str:
    """Lowercase and collapse whitespace for near-duplicate overlap checks."""
    return " ".join(text.split()).casefold()


def is_near_duplicate(
    text: str,
    forbidden_norm_texts: list[str],
    threshold: float = 0.85,
) -> bool:
    """Return True if normalized `text` matches any forbidden text with ratio >= threshold."""
    norm = normalize_for_dedup(text)
    if not norm:
        return False
    len_a = len(norm)
    for other in forbidden_norm_texts:
        len_b = len(other)
        if not len_b:
            continue
        # Necessary upper bound: 2 * min(len_a, len_b) / (len_a + len_b) >= threshold.
        if (2 * min(len_a, len_b)) / (len_a + len_b) < threshold:
            continue
        if norm == other or SequenceMatcher(None, norm, other).ratio() >= threshold:
            return True
    return False


def prepare_silver_candidates(
    train_rows: list[dict],
    forbidden_texts: list[str],
    *,
    forbidden_domains: set[str] | None = None,
    forbidden_sample_ids: set[str] | None = None,
    target_train: int = 2000,
    target_dev: int = 200,
    min_chars: int = 25,
    max_chars: int = 1200,
    dedup_threshold: float = 0.85,
    seed: int = 20261213,
) -> tuple[list[dict], list[dict], dict]:
    """Select leak-free VLSP train bilingual segments and split strictly by document into silver_train/silver_dev."""
    blocked_domains = forbidden_domains or {"Bat_dong_san", "Thu_tuc_to_tung"}
    blocked_ids = forbidden_sample_ids or set()
    forbidden_norm = [normalize_for_dedup(t) for t in forbidden_texts if t and t.strip()]

    eligible_by_doc: dict[str, list[dict]] = defaultdict(list)
    stats: Counter[str] = Counter()

    for row in train_rows:
        stats["total_input"] += 1
        domain = row.get("domain", "")
        sample_id = row.get("sample_id", "")
        text = row.get("text", "")
        en_text = row.get("en_text", "")
        if domain in blocked_domains or sample_id in blocked_ids:
            stats["skipped_forbidden_scope"] += 1
            continue
        if not (min_chars <= len(text.strip()) <= max_chars) or not en_text.strip():
            stats["skipped_length_or_missing_en"] += 1
            continue
        if row.get("kind") in ("keep", "name"):
            stats["skipped_non_text_kind"] += 1
            continue
        if is_near_duplicate(text, forbidden_norm, threshold=dedup_threshold):
            stats["skipped_near_duplicate"] += 1
            continue

        enriched = dict(row)
        enriched["has_entity_signal"] = bool(ENTITY_SIGNAL_RE.search(text))
        eligible_by_doc[sample_id].append(enriched)
        stats["eligible"] += 1

    rng = random.Random(seed)
    doc_ids = sorted(eligible_by_doc)
    rng.shuffle(doc_ids)

    total_target = target_train + target_dev
    dev_docs: list[str] = []
    train_docs: list[str] = []
    dev_count = 0

    for doc_id in doc_ids:
        doc_len = len(eligible_by_doc[doc_id])
        if dev_count < target_dev and (dev_count + doc_len <= target_dev * 1.25 or not dev_docs):
            dev_docs.append(doc_id)
            dev_count += doc_len
        else:
            train_docs.append(doc_id)

    def _stratified_sample(selected_docs: list[str], limit: int) -> list[dict]:
        pool = [row for doc_id in selected_docs for row in eligible_by_doc[doc_id]]
        signal = [r for r in pool if r["has_entity_signal"]]
        empty = [r for r in pool if not r["has_entity_signal"]]
        rng.shuffle(signal)
        rng.shuffle(empty)
        want_signal = min(len(signal), int(round(limit * 0.70)))
        want_empty = min(len(empty), limit - want_signal)
        chosen = signal[:want_signal] + empty[:want_empty]
        if len(chosen) < limit:
            leftover = signal[want_signal:] + empty[want_empty:]
            chosen.extend(leftover[: limit - len(chosen)])
        chosen.sort(key=lambda r: (r["sample_id"], r["start"]))
        return chosen

    silver_dev = _stratified_sample(dev_docs, target_dev)
    silver_train = _stratified_sample(train_docs, min(target_train, max(0, total_target - len(silver_dev))))
    stats["silver_train"] = len(silver_train)
    stats["silver_dev"] = len(silver_dev)
    return silver_train, silver_dev, dict(stats)


def bio_tokens_to_char_spans(
    tokens: list[str],
    tags: list[str],
    label_map: dict[str, str],
) -> tuple[str, list[dict]]:
    """Convert BIO/BILOU token sequences into whitespace-joined text and exact character [start, end) spans."""
    if len(tokens) != len(tags):
        raise ValueError(f"Token/tag length mismatch: {len(tokens)} vs {len(tags)}")

    offsets: list[tuple[int, int]] = []
    parts: list[str] = []
    cursor = 0
    for idx, token in enumerate(tokens):
        if idx > 0:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(token)
        cursor += len(token)
        offsets.append((start, cursor))
    text = "".join(parts)

    entities: list[dict] = []
    active_start: int | None = None
    active_end: int | None = None
    active_label: str | None = None

    def _flush() -> None:
        nonlocal active_start, active_end, active_label
        if active_start is not None and active_end is not None and active_label is not None:
            entities.append(
                {
                    "start": active_start,
                    "end": active_end,
                    "text": text[active_start:active_end],
                    "label": active_label,
                }
            )
        active_start = active_end = active_label = None

    for (tok_start, tok_end), raw_tag in zip(offsets, tags):
        tag = str(raw_tag).strip()
        if not tag or tag == "O":
            _flush()
            continue
        if "-" in tag:
            prefix, raw_type = tag.split("-", 1)
            prefix = prefix.upper()
        else:
            prefix, raw_type = "B", tag

        mapped = label_map.get(raw_type) or label_map.get(raw_type.upper())
        if not mapped:
            _flush()
            continue

        if prefix in ("B", "S", "U") or active_label != mapped:
            _flush()
            active_start, active_end, active_label = tok_start, tok_end, mapped
            if prefix in ("S", "U"):
                _flush()
        elif prefix in ("I", "L", "E"):
            active_end = tok_end
            if prefix in ("L", "E"):
                _flush()
        else:
            _flush()
    _flush()

    return text, entities


def map_pap_ner_records(
    records: list[dict],
    *,
    label_map: dict[str, str] | None = None,
    max_stratified: int = 2000,
    mt_sample_size: int = 200,
    seed: int = 20261213,
) -> dict:
    """Map PAP_NER test records (CQ -> CO_QUAN, VBPL -> VAN_BAN) into full, 2K-subset, and 200-MT sets."""
    mapping = label_map or PAP_NER_LABEL_MAP
    mapped_all: list[dict] = []

    for idx, rec in enumerate(records):
        proc_id = str(rec.get("procedure_id") or rec.get("doc_id") or f"proc_{idx // 20:04d}")
        seg_id = str(rec.get("segment_id") or rec.get("id") or f"PAP_NER/{proc_id}:SEG_{idx:06d}")
        if "tokens" in rec and ("ner_tags" in rec or "tags" in rec):
            tags = rec.get("ner_tags") if "ner_tags" in rec else rec["tags"]
            text, entities = bio_tokens_to_char_spans(rec["tokens"], tags, mapping)
        elif "text" in rec and "entities" in rec:
            text = rec["text"]
            entities = [
                {
                    "start": e["start"],
                    "end": e["end"],
                    "text": text[e["start"] : e["end"]],
                    "label": mapping[e["label"]],
                }
                for e in rec["entities"]
                if e.get("label") in mapping
            ]
        else:
            raise ValueError(f"Unsupported PAP_NER record format at index {idx}")

        mapped_all.append(
            {
                "segment_id": seg_id,
                "procedure_id": proc_id,
                "domain": "PAP_NER",
                "text": text,
                "entities": entities,
            }
        )

    rng = random.Random(seed)
    with_entities = [r for r in mapped_all if r["entities"]]
    without_entities = [r for r in mapped_all if not r["entities"]]
    rng.shuffle(with_entities)
    rng.shuffle(without_entities)

    ratio_ent = len(with_entities) / max(1, len(mapped_all))
    n_ent = min(len(with_entities), max(1, int(round(max_stratified * ratio_ent)))) if with_entities else 0
    n_empty = min(len(without_entities), max(0, max_stratified - n_ent))
    subset_2000 = with_entities[:n_ent] + without_entities[:n_empty]
    subset_2000.sort(key=lambda r: r["segment_id"])

    # Select entity-dense sentences from the densest (synthetic, 20-sentence) groups for Reference-Free EA-MT + DECR evaluation.
    by_proc: dict[str, list[dict]] = defaultdict(list)
    for r in with_entities:
        if len(r["text"]) >= 30:
            by_proc[r["procedure_id"]].append(r)

    ranked_procs = sorted(by_proc, key=lambda pid: (-len(by_proc[pid]), pid))
    mt_subset: list[dict] = []
    for pid in ranked_procs:
        if len(mt_subset) >= mt_sample_size:
            break
        remaining = mt_sample_size - len(mt_subset)
        mt_subset.extend(by_proc[pid][:remaining])

    return {
        "full_test": mapped_all,
        "subset_2000": subset_2000,
        "mt_subset_200": mt_subset,
    }


def map_intlawner_records(
    records: list[dict],
    label_map: dict[str, str] | None = None,
) -> list[dict]:
    """Map English IntLawNER test records into the LegalNER-Zero evaluation JSONL schema."""
    mapping = label_map or INTLAWNER_DEFAULT_LABEL_MAP
    mapped: list[dict] = []
    for idx, rec in enumerate(records):
        seg_id = str(rec.get("segment_id") or rec.get("sent_id") or rec.get("id") or f"IntLawNER:SEG_{idx:06d}")
        if "tokens" in rec and ("ner_tags" in rec or "tags" in rec):
            tags = rec.get("ner_tags") if "ner_tags" in rec else rec["tags"]
            text, entities = bio_tokens_to_char_spans(rec["tokens"], tags, mapping)
        elif "text" in rec and "entities" in rec:
            text = rec["text"]
            entities = []
            for e in rec["entities"]:
                raw_label = str(e.get("label", "")).upper()
                if raw_label in mapping:
                    entities.append(
                        {
                            "start": e["start"],
                            "end": e["end"],
                            "text": text[e["start"] : e["end"]],
                            "label": mapping[raw_label],
                        }
                    )
        elif "text" in rec and "sent_id" in rec:
            # Native IntLawNER schema: "label" is a list of {start, end, text, labels: [...]};
            # negative sentences omit the key entirely.
            text = rec["text"]
            entities = []
            for e in rec.get("label") or []:
                for raw_label in e.get("labels", []):
                    mapped_label = mapping.get(str(raw_label).upper())
                    if mapped_label:
                        entities.append(
                            {
                                "start": e["start"],
                                "end": e["end"],
                                "text": text[e["start"] : e["end"]],
                                "label": mapped_label,
                            }
                        )
        else:
            raise ValueError(f"Unsupported IntLawNER record format at index {idx}")

        mapped.append(
            {
                "segment_id": seg_id,
                "domain": "IntLawNER",
                **({"corpus": rec["corpus"]} if "corpus" in rec else {}),
                "text": text,
                "entities": entities,
            }
        )
    return mapped
