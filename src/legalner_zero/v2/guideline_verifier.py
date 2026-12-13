"""Deterministic View 3 guideline verifier, View 2 bilingual matching, and Tri-View consensus."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
import unicodedata

DOC_CODE_RE = re.compile(r"\b\d+(?:/\d{2,4})?/[A-Za-zĐđ][A-Za-zĐđ0-9-]*\b|\b\d{1,4}-[A-ZĐ]{1,6}\b")

# Ordered longest-first role/title prefixes to strip from CO_QUAN spans.
CO_QUAN_TITLE_PREFIX_RE = re.compile(
    r"^(?:(?:phó\s+)?tổng\s+cục\s+trưởng|"
    r"(?:phó\s+)?thủ\s+tướng|"
    r"(?:phó\s+)?chủ\s+tịch|"
    r"bộ\s+trưởng|thứ\s+trưởng|"
    r"chánh\s+thanh\s+tra|chánh\s+án|viện\s+trưởng|"
    r"người\s+đứng\s+đầu|"
    r"cục\s+trưởng|vụ\s+trưởng|giám\s+đốc|liên)\s+",
    re.IGNORECASE,
)

CO_QUAN_TRAILING_NOISE_RE = re.compile(
    r"(?:\s+nước\s+cộng\s+hòa\s+xã\s+hội\s+chủ\s+nghĩa\s+việt\s+nam(?:\s+khóa\s+[ivxlcdm\d]+)?|"
    r"\s+khóa\s+[ivxlcdm\d]+(?:\s*,?\s*kỳ\s+họp\s+thứ\s+\d+)?)+$",
    re.IGNORECASE,
)

VAN_BAN_LEADING_NOISE_RE = re.compile(
    r"^(?:dự\s+thảo\s+|(?:điểm\s+[a-zđ]|khoản\s+\d+[a-z]?|điều\s+\d+[a-z]?|"
    r"mục\s+(?:\d+[a-z]?|[ivxlcdm]+)|chương\s+(?:[ivxlcdm]+|\d+)|phụ\s+lục\s*[ivxlcdm\d]*)\s*[,.;:]?\s*)+",
    re.IGNORECASE,
)

VAN_BAN_TRAILING_DATE_OR_ISSUER_RE = re.compile(
    r"(?:\s+ngày\s+\d{1,2}(?:/\d{1,2}/\d{2,4}|\s+tháng\s+\d{1,2}\s+năm\s+\d{4})"
    r"|\s+của\s+(?:thủ\s+tướng\s+chính\s+phủ|chính\s+phủ|bộ\s+trưởng[^,.;]*|"
    r"bộ\s+[^,.;]*|tổng\s+cục\s+[^,.;]*|ủy\s+ban\s+[^,.;]*))+$",
    re.IGNORECASE,
)

# Section 4 non-entity phrases from Quy-tac-gan-nhan-v9.md.
CO_QUAN_EXCLUSIONS = frozenset(
    {
        "cơ quan",
        "cơ quan khác",
        "cơ quan có thẩm quyền",
        "cơ quan nhà nước có thẩm quyền",
        "cơ quan nhà nước",
        "cơ quan chuyên môn",
        "cơ quan thuế",
        "cơ quan quản lý",
        "tòa án",
        "tòa án có thẩm quyền",
        "tòa án nước ngoài",
        "hội đồng trọng tài",
        "nhà nước",
        "trung ương",
        "địa phương",
        "hải quan",
        "ủy ban",
        "bộ",
        "các bộ",
        "cơ quan ngang bộ",
        "các cấp",
        "các ngành",
        "ban chỉ đạo",
        "ban thư ký",
        "chánh văn phòng",
        "tổ chức khác",
    }
)

VAN_BAN_EXCLUSIONS = frozenset(
    {
        "luật",
        "bộ luật",
        "nghị định",
        "thông tư",
        "quyết định",
        "quy chế",
        "luật này",
        "bộ luật này",
        "nghị định này",
        "thông tư này",
        "quyết định này",
        "quy chế này",
        "luật đó",
        "nghị định đó",
        "nghị định hướng dẫn",
        "văn bản quy phạm pháp luật",
        "văn bản pháp luật",
        "điều ước quốc tế",
        "pháp luật về đất đai",
        "công văn",
        "công điện",
    }
)

VAN_BAN_NON_NORM_PREFIX_RE = re.compile(
    r"^(?:công\s+điện|công\s+văn|báo\s+cáo|thông\s+báo|tờ\s+trình|bản\s+án|hồ\s+sơ|số\s*:)\b",
    re.IGNORECASE,
)

EN_STOPWORDS = frozenset({"the", "of", "and", "for", "in", "on", "to", "a", "an", "under", "no", "number"})

_EN_TOKEN_CANONICAL = {
    "minister": "ministry",
    "ministers": "ministry",
    "ministries": "ministry",
    "governments": "government",
    "departments": "department",
    "courts": "court",
    "committees": "committee",
    "agencies": "agency",
    "commissions": "commission",
    "councils": "council",
    "authorities": "authority",
    "bureaus": "bureau",
    "offices": "office",
    "directorates": "directorate",
    "inspectorates": "inspectorate",
    "provinces": "province",
    "provincial": "province",
    "municipalities": "municipality",
    "municipal": "municipality",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()


def _strip_edge_punctuation(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start] in " \t\r\n,;.\"'“”‘’()[]":
        start += 1
    while end > start and text[end - 1] in " \t\r\n,;.\"'“”‘’()[]":
        end -= 1
    return start, end


def verify_and_calibrate_span(
    text: str,
    start: int,
    end: int,
    label: str,
    *,
    is_document_header: bool = False,
) -> dict:
    """Apply View 3 deterministic v9 guideline rules to calibrate or reject a candidate span."""
    if label not in ("CO_QUAN", "VAN_BAN") or not (0 <= start < end <= len(text)):
        raise ValueError(f"Invalid span [{start}, {end}) or label {label!r}")

    orig_start, orig_end = start, end
    orig_text = text[orig_start:orig_end]
    start, end = _strip_edge_punctuation(text, start, end)
    if start >= end:
        return {"status": "rejected", "reason": "empty_after_strip", "hard_negative": None}

    cur_text = text[start:end]
    hard_negative: dict | None = None

    if label == "CO_QUAN":
        while True:
            match = CO_QUAN_TITLE_PREFIX_RE.match(cur_text)
            if not match:
                break
            start += match.end()
            cur_text = text[start:end]
        trail = CO_QUAN_TRAILING_NOISE_RE.search(cur_text)
        if trail:
            end = start + trail.start()
        start, end = _strip_edge_punctuation(text, start, end)
        if start >= end:
            return {"status": "rejected", "reason": "title_only", "hard_negative": {
                "start": orig_start, "end": orig_end, "text": orig_text,
                "label": label, "negative_type": "title_only",
            }}
        norm = _normalize_text(text[start:end])
        if norm in CO_QUAN_EXCLUSIONS:
            return {
                "status": "rejected",
                "reason": "co_quan_exclusion",
                "hard_negative": {
                    "start": orig_start, "end": orig_end, "text": orig_text,
                    "label": label, "negative_type": "generic_agency_exclusion",
                },
            }
    else:
        if VAN_BAN_NON_NORM_PREFIX_RE.match(cur_text):
            return {
                "status": "rejected",
                "reason": "non_normative_doc_type",
                "hard_negative": {
                    "start": orig_start, "end": orig_end, "text": orig_text,
                    "label": label, "negative_type": "non_normative_doc",
                },
            }
        lead = VAN_BAN_LEADING_NOISE_RE.match(cur_text)
        if lead:
            start += lead.end()
            cur_text = text[start:end]

        if DOC_CODE_RE.search(cur_text):
            trail = VAN_BAN_TRAILING_DATE_OR_ISSUER_RE.search(cur_text)
            if trail:
                end = start + trail.start()
        else:
            # Without a document code, preserve trailing issuance date, only strip "của <agency>".
            issuer_only = re.search(
                r"\s+của\s+(?:thủ\s+tướng\s+chính\s+phủ|chính\s+phủ|bộ\s+trưởng[^,.;]*|bộ\s+[^,.;]*)$",
                cur_text,
                re.IGNORECASE,
            )
            if issuer_only:
                end = start + issuer_only.start()

        start, end = _strip_edge_punctuation(text, start, end)
        if start >= end:
            return {"status": "rejected", "reason": "index_only", "hard_negative": {
                "start": orig_start, "end": orig_end, "text": orig_text,
                "label": label, "negative_type": "clause_index_only",
            }}
        norm = _normalize_text(text[start:end])
        if norm in VAN_BAN_EXCLUSIONS or (is_document_header and DOC_CODE_RE.search(norm) is None):
            return {
                "status": "rejected",
                "reason": "van_ban_exclusion",
                "hard_negative": {
                    "start": orig_start, "end": orig_end, "text": orig_text,
                    "label": label, "negative_type": "generic_or_self_doc",
                },
            }

    if (start, end) != (orig_start, orig_end):
        hard_negative = {
            "start": orig_start,
            "end": orig_end,
            "text": orig_text,
            "label": label,
            "negative_type": "boundary_overshoot",
            "calibrated_text": text[start:end],
        }
        status = "trimmed"
    else:
        status = "kept"

    return {
        "status": status,
        "reason": "ok" if status == "kept" else "boundary_calibrated",
        "span": {"start": start, "end": end, "text": text[start:end], "label": label},
        "hard_negative": hard_negative,
    }


def _normalize_doc_code(code: str) -> str:
    return unicodedata.normalize("NFC", code).strip().upper().replace("Đ", "D")


def _en_content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return {
        _EN_TOKEN_CANONICAL.get(tok, tok)
        for tok in tokens
        if tok not in EN_STOPWORDS and len(tok) > 1
    }


def verify_bilingual_match(
    vi_span: str,
    label: str,
    en_gloss: str,
    en_text: str,
    en_entities: list[str] | None = None,
) -> dict:
    """View 2 cross-lingual check verifying whether a Vietnamese span aligns with the parallel English text."""
    en_lower = re.sub(r"\s+", " ", unicodedata.normalize("NFC", en_text)).strip().casefold()

    if label == "VAN_BAN":
        codes = DOC_CODE_RE.findall(vi_span)
        if codes:
            norm_en = _normalize_doc_code(en_text)
            matched_codes = [c for c in codes if _normalize_doc_code(c) in norm_en]
            if matched_codes:
                return {"matched": True, "matched_en": matched_codes[0], "bilingual_score": 1.0}
            return {"matched": False, "matched_en": "", "bilingual_score": 0.0}

    candidates = []
    if en_gloss and en_gloss.strip():
        candidates.append(en_gloss.strip())
    if en_entities:
        candidates.extend(e.strip() for e in en_entities if e and e.strip())

    best_score = 0.0
    best_en = ""
    en_tokens = _en_content_tokens(en_lower)

    for cand in candidates:
        cand_norm = re.sub(r"\s+", " ", cand).strip().casefold()
        if not cand_norm:
            continue
        if cand_norm in en_lower:
            return {"matched": True, "matched_en": cand, "bilingual_score": 1.0}
        cand_tokens = _en_content_tokens(cand_norm)
        if not cand_tokens:
            continue
        recall = len(cand_tokens & en_tokens) / len(cand_tokens)
        if recall > best_score:
            best_score = recall
            best_en = cand

    return {
        "matched": best_score >= 0.75,
        "matched_en": best_en if best_score >= 0.75 else "",
        "bilingual_score": round(best_score, 4),
    }


def aggregate_triview_consensus(
    vi_text: str,
    en_text: str,
    view1_runs: list[list[dict]],
    en_entities: list[str] | None = None,
    *,
    min_votes: int = 2,
    is_document_header: bool = False,
) -> dict:
    """Aggregate K stochastic View 1 runs with View 2 bilingual matching and View 3 calibration."""
    if not view1_runs:
        raise ValueError("view1_runs must contain at least one run")

    vote_counts: Counter[tuple[int, int, str]] = Counter()
    gloss_pools: dict[tuple[int, int, str], list[str]] = defaultdict(list)
    hard_negatives: list[dict] = []
    seen_neg_keys: set[tuple[int, int, str]] = set()

    for run in view1_runs:
        seen_in_run: set[tuple[int, int, str]] = set()
        for pred in run:
            verdict = verify_and_calibrate_span(
                vi_text,
                pred["start"],
                pred["end"],
                pred["label"],
                is_document_header=is_document_header,
            )
            neg = verdict.get("hard_negative")
            if neg:
                neg_key = (neg["start"], neg["end"], neg["negative_type"])
                if neg_key not in seen_neg_keys:
                    seen_neg_keys.add(neg_key)
                    hard_negatives.append(neg)
            if verdict["status"] == "rejected":
                continue

            span = verdict["span"]
            key = (span["start"], span["end"], span["label"])
            if key not in seen_in_run:
                seen_in_run.add(key)
                vote_counts[key] += 1
            if isinstance(pred.get("en_gloss"), str) and pred["en_gloss"].strip():
                gloss_pools[key].append(pred["en_gloss"].strip())

    total_runs = len(view1_runs)
    accepted: list[dict] = []
    glossary_pairs: list[dict] = []

    for key, votes in sorted(vote_counts.items()):
        if votes < min_votes:
            continue
        start, end, label = key
        span_text = vi_text[start:end]
        glosses = gloss_pools.get(key, [])
        top_gloss = Counter(glosses).most_common(1)[0][0] if glosses else ""
        biling = verify_bilingual_match(span_text, label, top_gloss, en_text, en_entities)

        tier = "high" if biling["matched"] else "medium"
        weight = 1.0 if tier == "high" else 0.5
        accepted.append(
            {
                "start": start,
                "end": end,
                "text": span_text,
                "label": label,
                "votes": votes,
                "vote_ratio": round(votes / total_runs, 4),
                "bilingual_matched": biling["matched"],
                "bilingual_score": biling["bilingual_score"],
                "en_gloss": biling["matched_en"] or top_gloss,
                "consensus_tier": tier,
                "sample_weight": weight,
            }
        )
        if biling["matched"] and (biling["matched_en"] or top_gloss):
            glossary_pairs.append(
                {
                    "vi": span_text,
                    "en": biling["matched_en"] or top_gloss,
                    "label": label,
                }
            )

    return {
        "entities": accepted,
        "hard_negatives": hard_negatives,
        "glossary_pairs": glossary_pairs,
    }
