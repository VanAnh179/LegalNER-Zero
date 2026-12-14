"""Zero-leakage VLSP silver candidate preparation and external legal benchmark mappers (PAP_NER, IntLawNER)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import Counter, defaultdict
from itertools import zip_longest
import random
import re
import unicodedata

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

BLOCKED_TEST_DOMAINS = frozenset({"Bat_dong_san", "Thu_tuc_to_tung"})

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
    """NFC, lowercase and collapse whitespace for near-duplicate overlap checks."""
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def similarity_ratio(a: str, b: str) -> float:
    """r = 2 * LCS(a, b) / (len(a) + len(b)), exact and symmetric.

    It is never lower than difflib's ratio, so filtering on it also leaves no difflib pair above the
    threshold. difflib itself is not used: its default "autojunk" heuristic understates the similarity
    of strings of 200 characters or more.
    """
    total = len(a) + len(b)
    return 2 * _lcs_length(_char_masks(b), len(b), a) / total if total else 1.0


def _char_masks(text: str) -> dict[str, int]:
    masks: dict[str, int] = {}
    for index, char in enumerate(text):
        masks[char] = masks.get(char, 0) | (1 << index)
    return masks


def _lcs_length(masks: dict[str, int], length: int, other: str) -> int:
    """Bit-parallel longest-common-subsequence length (Hyyro)."""
    full = (1 << length) - 1
    row = full
    for char in other:
        match = row & masks.get(char, 0)
        row = ((row + match) | (row - match)) & full
    return length - row.bit_count()


class NearDuplicateIndex:
    """Normalized texts searchable for any entry with similarity_ratio >= threshold."""

    def __init__(self, threshold: float = 0.85) -> None:
        self.threshold = threshold
        self._exact: set[str] = set()
        self._by_length: list[tuple[int, int]] = []
        self._items: list[tuple[str, dict[str, int], Counter]] = []

    def add(self, norm: str) -> None:
        if not norm or norm in self._exact:
            return
        self._exact.add(norm)
        insort(self._by_length, (len(norm), len(self._items)))
        self._items.append((norm, _char_masks(norm), Counter(norm)))

    def has_match(self, norm: str) -> bool:
        if not norm:
            return False
        if norm in self._exact:
            return True
        size = len(norm)
        t = self.threshold
        # r <= 2 * min(len) / (sum of len) bounds the length of any possible match.
        low = bisect_left(self._by_length, (int(size * t / (2 - t)), -1))
        high = bisect_right(self._by_length, (int(size * (2 - t) / t) + 1, len(self._items)))
        chars = Counter(norm)
        for other_size, index in self._by_length[low:high]:
            other, masks, other_chars = self._items[index]
            needed = t * (size + other_size) / 2
            if sum(min(n, other_chars[c]) for c, n in chars.items()) < needed:
                continue  # cheap upper bound on the common subsequence
            if _lcs_length(masks, other_size, norm) >= needed - 1e-9:
                return True
        return False


def is_near_duplicate(
    text: str,
    forbidden_norm_texts: list[str],
    threshold: float = 0.85,
) -> bool:
    """Return True if normalized `text` matches any forbidden text with ratio >= threshold."""
    index = NearDuplicateIndex(threshold)
    for other in forbidden_norm_texts:
        index.add(other)
    return index.has_match(normalize_for_dedup(text))


def group_duplicate_documents(rows: list[dict], threshold: float = 0.85) -> dict[str, str]:
    """Map sample_id -> group id, joining documents whose segment sets overlap (Jaccard >= threshold).

    The VLSP train CSV files the same document under several domains, so scope blocking and the
    train/dev split have to work on document groups rather than on sample_id alone.
    """
    segments: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        norm = normalize_for_dedup(row.get("text", ""))
        if len(norm) >= 25:
            segments[row.get("sample_id", "")].add(norm)
        else:
            segments[row.get("sample_id", "")]  # keep documents made of short segments only

    parent = {doc: doc for doc in segments}

    def find(doc: str) -> str:
        while parent[doc] != doc:
            parent[doc] = parent[parent[doc]]
            doc = parent[doc]
        return doc

    docs = sorted(segments)
    for i, a in enumerate(docs):
        for b in docs[i + 1:]:
            small, large = sorted((len(segments[a]), len(segments[b])))
            if not small or small < threshold * large:
                continue
            shared = len(segments[a] & segments[b])
            if shared >= threshold * (small + large - shared):
                parent[find(b)] = find(a)
    return {doc: find(doc) for doc in docs}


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
    max_dev_per_doc: int = 20,
) -> tuple[list[dict], list[dict], dict]:
    """Select leak-free VLSP train bilingual segments and split strictly by document into silver_train/silver_dev."""
    blocked_domains = forbidden_domains or BLOCKED_TEST_DOMAINS
    blocked_ids = forbidden_sample_ids or set()
    eval_index = NearDuplicateIndex(dedup_threshold)
    for text in forbidden_texts:
        eval_index.add(normalize_for_dedup(text))

    groups = group_duplicate_documents(train_rows, dedup_threshold)
    test_groups = {groups[r.get("sample_id", "")] for r in train_rows if r.get("domain", "") in blocked_domains}

    eligible_by_doc: dict[str, list[dict]] = defaultdict(list)
    stats: Counter[str] = Counter()
    eval_cache: dict[str, bool] = {}

    for row in train_rows:
        stats["total_input"] += 1
        domain = row.get("domain", "")
        sample_id = row.get("sample_id", "")
        text = row.get("text", "")
        en_text = row.get("en_text", "")
        if domain in blocked_domains or sample_id in blocked_ids:
            stats["skipped_forbidden_scope"] += 1
            continue
        if groups[sample_id] in test_groups:
            stats["skipped_copy_of_test_domain_document"] += 1
            continue
        if not (min_chars <= len(text.strip()) <= max_chars) or not en_text.strip():
            stats["skipped_length_or_missing_en"] += 1
            continue
        if row.get("kind") in ("keep", "name"):
            stats["skipped_non_text_kind"] += 1
            continue
        norm = normalize_for_dedup(text)
        if norm not in eval_cache:
            eval_cache[norm] = eval_index.has_match(norm)
        if eval_cache[norm]:
            stats["skipped_near_duplicate"] += 1
            continue

        enriched = dict(row)
        enriched["has_entity_signal"] = bool(ENTITY_SIGNAL_RE.search(text))
        eligible_by_doc[groups[sample_id]].append(enriched)
        stats["eligible"] += 1

    rng = random.Random(seed)
    doc_ids = sorted(eligible_by_doc)
    rng.shuffle(doc_ids)
    chosen_index = NearDuplicateIndex(dedup_threshold)

    def _take(pool: list[dict], limit: int) -> list[dict]:
        """Pick up to `limit` rows (70% with an entity signal) that duplicate nothing picked so far."""
        signal = [r for r in pool if r["has_entity_signal"]]
        empty = [r for r in pool if not r["has_entity_signal"]]
        rng.shuffle(signal)
        rng.shuffle(empty)
        picked: list[dict] = []

        def _fill(source: list[dict], cursor: int, stop: int) -> int:
            while cursor < len(source) and len(picked) < stop:
                norm = normalize_for_dedup(source[cursor]["text"])
                if chosen_index.has_match(norm):
                    stats["skipped_duplicate_within_silver"] += 1
                else:
                    chosen_index.add(norm)
                    picked.append(source[cursor])
                cursor += 1
            return cursor

        want_signal = int(round(limit * 0.70))
        used_signal = _fill(signal, 0, want_signal)
        used_empty = _fill(empty, 0, limit)
        _fill(signal, used_signal, limit)
        _fill(empty, used_empty, limit)
        return picked

    # Dev first: a few segments per document, taking documents from each domain in turn.
    by_domain: dict[str, list[str]] = defaultdict(list)
    for doc_id in doc_ids:
        by_domain[eligible_by_doc[doc_id][0].get("domain", "")].append(doc_id)
    dev_order = [d for turn in zip_longest(*(by_domain[k] for k in sorted(by_domain))) for d in turn if d is not None]
    silver_dev: list[dict] = []
    dev_docs: set[str] = set()
    for doc_id in dev_order:
        if len(silver_dev) >= target_dev:
            break
        picked = _take(eligible_by_doc[doc_id], min(max_dev_per_doc, target_dev - len(silver_dev)))
        if picked:
            dev_docs.add(doc_id)
            silver_dev.extend(picked)

    train_pool = [row for doc_id in doc_ids if doc_id not in dev_docs for row in eligible_by_doc[doc_id]]
    silver_train = _take(train_pool, target_train)
    for split in (silver_train, silver_dev):
        split.sort(key=lambda r: (r["sample_id"], r["start"]))
    stats["silver_train"] = len(silver_train)
    stats["silver_dev"] = len(silver_dev)
    return silver_train, silver_dev, dict(stats)


def verify_silver_split(
    silver_train: list[dict],
    silver_dev: list[dict],
    forbidden_texts: list[str],
    *,
    blocked_domains: set[str] | None = None,
    threshold: float = 0.85,
) -> dict:
    """Recount duplicates and overlap on the final split; every count must be zero."""
    blocked = blocked_domains or BLOCKED_TEST_DOMAINS
    eval_index = NearDuplicateIndex(threshold)
    for text in forbidden_texts:
        eval_index.add(normalize_for_dedup(text))

    seen = NearDuplicateIndex(threshold)
    within = {"train": 0, "dev": 0}
    across = 0
    for row in silver_dev:
        norm = normalize_for_dedup(row["text"])
        within["dev"] += seen.has_match(norm)
        seen.add(norm)
    dev_index, train_index = seen, NearDuplicateIndex(threshold)
    for row in silver_train:
        norm = normalize_for_dedup(row["text"])
        within["train"] += train_index.has_match(norm)
        across += dev_index.has_match(norm)
        train_index.add(norm)

    rows = silver_train + silver_dev
    ids = [r["segment_id"] for r in rows]
    return {
        "near_duplicate_segments_within_train": within["train"],
        "near_duplicate_segments_within_dev": within["dev"],
        "train_segments_near_duplicate_of_dev": across,
        "segments_near_duplicate_of_dev40_test120": sum(
            eval_index.has_match(normalize_for_dedup(r["text"])) for r in rows
        ),
        "sample_id_overlap_train_dev": len(
            {r["sample_id"] for r in silver_train} & {r["sample_id"] for r in silver_dev}
        ),
        "duplicate_segment_ids": len(ids) - len(set(ids)),
        "rows_from_test_domains": sum(r.get("domain") in blocked for r in rows),
    }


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
