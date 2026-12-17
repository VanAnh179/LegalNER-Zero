"""Clean dynamic_glossary_train.jsonl before it is loaded into the Stage 3 MT term memory (T50, Gate 1 note 3).

A glossary pair is (vi, en, label, frequency): a silver entity whose View 2 English gloss matched the parallel text.
The cleaner merges spelling variants of the same pair, then drops a merged pair for any of these reasons:

1. view3:*        the current View 3 rules (verify_and_calibrate_span) reject or trim the VI span on its own.
2. v9:*           v9 exclusions that View 3 does not encode yet (titles, relative levels, practice offices,
                  bare sector/type words, blank form numbers). Each rule cites its v9 clause.
3. context:*      needs the silver segments and their source documents: an abbreviation that only occurs inside a
                  document code (CO_QUAN 6), or a name cut at a hard line break of the source (section 2, fragment).
4. freq1_en_code_only  Gate 1 note 3: seen once, and the EN side is only the document number.
5. en:*           the EN side cannot be a translation of the VI side (title leaked from the stripped VI, article
                  index, wrong document type, missing document number). Can be turned off.

Pairs whose EN is only the document number and that were seen at least twice are kept, marked en_kind=code_only:
they teach number preservation, not translation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Iterable, Mapping

from legalner_zero.v2.guideline_verifier import (
    DOC_CODE_RE,
    _normalize_doc_code,
    _normalize_text,
    verify_and_calibrate_span,
)

REASON_ORDER = (
    "view3",
    "v9",
    "context",
    "freq1_en_code_only",
    "en",
)

_WORD_END = r"(?![^\W\d_])"


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def merge_key(vi: str, en: str, label: str) -> tuple[str, str, str]:
    """Same pair up to whitespace, case and tone-mark placement (Uỷ/Ủy, Toà/Tòa)."""
    return _normalize_text(vi), normalize_space(en).casefold(), label


# ---------------------------------------------------------------- EN side is only a document number

_EN_NUMBER_WORDS_RE = re.compile(r"(?i)\b(?:no|number|số)\b\.?|[\s:.,;()#]")


def en_is_code_only(en: str) -> bool:
    if not DOC_CODE_RE.search(en):
        return False
    return _EN_NUMBER_WORDS_RE.sub("", DOC_CODE_RE.sub("", en)) == ""


# ---------------------------------------------------------------- v9 exclusions not encoded in View 3

_V9_TITLE_RE = re.compile(rf"^(?:phó\s+)?(?:[^\W\d_]+\s+)?trưởng{_WORD_END}")
_V9_RELATIVE_RE = re.compile(
    r"(?:cùng\s+cấp|có\s+liên\s+quan|liên\s+quan|các\s+địa\s+phương|cấp\s+(?:sơ|phúc)\s+thẩm|chuyên\s+ngành)$"
)
_V9_NOT_STATE_RE = re.compile(
    rf"^(?:văn\s+phòng\s+(?:công\s+chứng|luật\s+sư|thừa\s+phát\s+lại)|công\s+ty|doanh\s+nghiệp"
    rf"|ngân\s+hàng\s+thương\s+mại){_WORD_END}"
)
_V9_BARE_TYPE_RE = re.compile(
    r"^(?:công\s+an|cảnh\s+sát|quản\s+lý\s+thị\s+trường|chi\s+nhánh|tổ\s+chức\s+quốc\s+tế|lãnh\s+sự"
    r"|ban\s+quản\s+lý\s+(?:các\s+)?khu\s+(?:công\s+nghiệp|kinh\s+tế|chế\s+xuất))$"
)
_V9_BLANK_NUMBER_RE = re.compile(r"(?:^|số\s*:?)\s*[.…_]*\s*/\s*\d{2,4}/")


def v9_vi_violation(vi: str, label: str) -> str | None:
    """Return a v9 reason when the VI phrase is not an entity on its own, else None."""
    norm = _normalize_text(vi)
    if label == "CO_QUAN":
        if _V9_TITLE_RE.match(norm):
            return "v9:title_only"  # CO_QUAN 4: a title, not the agency
        if _V9_RELATIVE_RE.search(norm):
            return "v9:relative_or_generic"  # section 4: relative level / generic scope, no definite agency
        if _V9_NOT_STATE_RE.match(norm):
            return "v9:not_state_body"  # section 1: practice offices and businesses are not CO_QUAN
        if _V9_BARE_TYPE_RE.match(norm):
            return "v9:bare_type_or_sector"  # section 4: sector or unit type standing alone
    elif _V9_BLANK_NUMBER_RE.search(norm):
        return "v9:blank_form_number"  # VAN_BAN 8: number left blank in a form
    return None


def view3_violation(vi: str, label: str) -> str | None:
    """Run the current View 3 rules on the VI phrase standing alone."""
    if not vi.strip():
        return "view3:empty"
    verdict = verify_and_calibrate_span(vi, 0, len(vi), label)
    if verdict["status"] == "rejected":
        return f"view3:{verdict['reason']}"
    if verdict["status"] == "trimmed" and normalize_space(verdict["span"]["text"]) != normalize_space(vi):
        return "view3:trimmed"
    return None


# ---------------------------------------------------------------- EN side checks

_EN_TITLE_RE = re.compile(
    r"^(?:deputy\s+|vice\s+)?(?:prime\s+minister|minister|chairman|chairperson|director|head|chief|president"
    r"|commander|procurator|governor|inspector(?:\s+general)?)\b",
    re.IGNORECASE,
)
_EN_INDEX_RE = re.compile(r"\b(?:article|clause|point|chapter)\s+\d", re.IGNORECASE)
# Longest VI type first: "nghị định thư" before "nghị định", "bộ luật" before "luật".
_DOC_TYPES = (
    ("nghị định thư", r"protocol"),
    ("nghị định", r"decree"),
    ("nghị quyết", r"resolution"),
    ("thông tư", r"circular"),
    ("quyết định", r"decision"),
    ("chỉ thị", r"directive"),
    ("pháp lệnh", r"ordinance"),
    ("bộ luật", r"code"),
    ("luật", r"law|code"),
    ("hiến pháp", r"constitution"),
    ("công ước", r"convention"),
    ("hiệp định", r"agreement"),
    ("hiệp ước", r"treaty"),
)


# Issue dates are not the document's number; an EN gloss may leave them out.
_VI_DATE_RE = re.compile(
    r"ngày\s+\d{1,2}(?:\s+tháng\s+\d{1,2}\s+năm\s+\d{4}|/\d{1,2}/\d{2,4})|năm\s+\d{4}", re.IGNORECASE
)


def expected_en_doc_type(vi: str) -> str | None:
    norm = _normalize_text(vi)
    for vi_type, en_pattern in _DOC_TYPES:
        if re.match(rf"{vi_type}{_WORD_END}", norm):
            return en_pattern
    return None


def en_violations(vi: str, en: str, label: str) -> list[str]:
    reasons: list[str] = []
    if label == "CO_QUAN":
        if _EN_TITLE_RE.match(en.strip()):
            reasons.append("en:title_leak")
        return reasons
    if _EN_INDEX_RE.search(en):
        reasons.append("en:index_leak")  # VAN_BAN 5: the article index is not part of the name
    if en_is_code_only(en):
        return reasons
    expected = expected_en_doc_type(vi)
    if expected and not re.search(rf"\b(?:{expected})\b", en, re.IGNORECASE):
        reasons.append("en:doc_type_mismatch")
    vi_numbers = set(re.findall(r"\d+", _VI_DATE_RE.sub(" ", vi)))
    if vi_numbers and not vi_numbers & set(re.findall(r"\d+", en)):
        reasons.append("en:number_missing")  # "Quyết định số 595-TTg" -> "Decision": the number is gone
    return reasons


# ---------------------------------------------------------------- context rules (silver + source documents)

_ABBREVIATION_RE = re.compile(r"^[A-ZĐ][A-ZĐ0-9&]{1,14}$")
_SOFT_WRAP_RE = re.compile(r"^[ \t]*\r?\n[ \t]*([^\W\d_][^\s,;.()]*)")


def index_occurrences(
    silver_rows: Iterable[Mapping],
    segment_offsets: Mapping[str, tuple[str, int]],
) -> tuple[dict[tuple[str, str, str], list[dict]], set[str]]:
    """Map each glossary pair (vi, en, label) to its silver occurrences, with the source text around it.

    segment_offsets maps segment_id -> (document text, segment start in the document). Returns the occurrences and the
    normalized text of every silver entity (used to tell a cut name from a complete one).
    """
    occurrences: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    known: set[str] = set()
    for row in silver_rows:
        document, seg_start = segment_offsets[row["segment_id"]]
        if document[seg_start : seg_start + len(row["text"])] != row["text"]:
            raise ValueError(f"{row['segment_id']}: segment text differs from its source document")
        for entity in row["entities"]:
            known.add(_normalize_text(entity["text"]))
            if not (entity.get("bilingual_matched") and entity.get("en_gloss")):
                continue
            start, end = seg_start + entity["start"], seg_start + entity["end"]
            occurrences[(entity["text"], entity["en_gloss"], entity["label"])].append(
                {
                    "split": row.get("split", ""),
                    "segment_id": row["segment_id"],
                    "before": document[max(0, start - 60) : start],
                    "after": document[end : end + 60],
                }
            )
    return dict(occurrences), known


def _is_cut_at_wrap(vi: str, label: str, after: str, known: set[str]) -> bool:
    match = _SOFT_WRAP_RE.match(after)
    if not match:
        return False
    if label == "VAN_BAN" and DOC_CODE_RE.search(vi.split()[-1] if vi.split() else ""):
        return False  # a reference ends with its number (VAN_BAN 1)
    vi_norm = _normalize_text(vi)
    nxt = _normalize_text(match.group(1))
    extended = f"{vi_norm} {nxt}"
    if any(name == extended or name.startswith(extended + " ") for name in known):
        return True
    bigram = f"{vi_norm.split(' ')[-1]} {nxt}"
    return any(re.search(rf"(?<![^\W\d_]){re.escape(bigram)}{_WORD_END}", name) for name in known)


def context_violations(vi: str, label: str, occurrences: list[dict], known: set[str]) -> list[str]:
    if not occurrences:
        return []
    reasons: list[str] = []
    if label == "CO_QUAN" and _ABBREVIATION_RE.match(vi.strip()):
        if all(o["before"].endswith(("-", "/")) or o["after"].startswith(("-", "/")) for o in occurrences):
            reasons.append("context:code_fragment")  # CO_QUAN 6: code inside a document number
    if all(_is_cut_at_wrap(vi, label, o["after"], known) for o in occurrences):
        reasons.append("context:cut_at_line_break")  # section 2: fragment left by a hard line break
    return reasons


# ---------------------------------------------------------------- merge and clean


def merge_pairs(rows: Iterable[Mapping]) -> list[dict]:
    """Merge pairs that differ only in whitespace, case or tone-mark placement; sum their frequencies."""
    groups: dict[tuple[str, str, str], list[Mapping]] = defaultdict(list)
    for row in rows:
        groups[merge_key(row["vi"], row["en"], row["label"])].append(row)
    merged: list[dict] = []
    for key, members in groups.items():
        vi_counts: Counter[str] = Counter()
        en_counts: Counter[str] = Counter()
        for m in members:
            vi_counts[normalize_space(m["vi"])] += int(m["frequency"])
            en_counts[normalize_space(m["en"])] += int(m["frequency"])
        merged.append(
            {
                "vi": vi_counts.most_common(1)[0][0],
                "en": en_counts.most_common(1)[0][0],
                "label": key[2],
                "frequency": sum(int(m["frequency"]) for m in members),
                "vi_variants": sorted(vi_counts),
                "source_pairs": [(m["vi"], m["en"], m["label"]) for m in members],
            }
        )
    return merged


def clean_glossary(
    rows: list[Mapping],
    *,
    occurrences: Mapping[tuple[str, str, str], list[dict]] | None = None,
    known_entities: set[str] | None = None,
    drop_en_violations: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Return (kept, dropped). Every merged pair gets `reasons`; it is dropped when any enabled reason applies."""
    kept: list[dict] = []
    dropped: list[dict] = []
    for pair in merge_pairs(rows):
        vi, en, label = pair["vi"], pair["en"], pair["label"]
        source_vi = pair["source_pairs"][0][0]
        reasons: list[str] = []
        view3 = view3_violation(source_vi, label)
        if view3:
            reasons.append(view3)
        v9 = v9_vi_violation(vi, label)
        if v9:
            reasons.append(v9)
        if occurrences is not None:
            occ = [o for key in pair["source_pairs"] for o in occurrences.get(tuple(key), [])]
            reasons.extend(context_violations(source_vi, label, occ, known_entities or set()))
            pair["splits"] = sorted({o["split"] for o in occ if o.get("split")})
        code_only = en_is_code_only(en)
        if code_only and pair["frequency"] == 1:
            reasons.append("freq1_en_code_only")
        en_reasons = en_violations(vi, en, label)
        reasons.extend(en_reasons)

        pair["en_kind"] = "code_only" if code_only else "translation"
        pair["reasons"] = reasons
        blocking = [r for r in reasons if drop_en_violations or not r.startswith("en:")]
        pair["source_pairs"] = [list(p) for p in pair["source_pairs"]]
        (dropped if blocking else kept).append(pair)

    _mark_preferred(kept)
    order = lambda p: (p["label"], -p["frequency"], p["vi"], p["en"])  # noqa: E731
    return sorted(kept, key=order), sorted(dropped, key=order)


def _mark_preferred(kept: list[dict]) -> None:
    """For each VI term, the most frequent kept EN translation is preferred (ties: first by EN text)."""
    by_vi: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for pair in kept:
        by_vi[(_normalize_text(pair["vi"]), pair["label"])].append(pair)
    for members in by_vi.values():
        translations = [p for p in members if p["en_kind"] == "translation"] or members
        best = min(translations, key=lambda p: (-p["frequency"], p["en"]))
        for p in members:
            p["preferred"] = p is best
            p["en_alternatives"] = len(members)


def primary_reason(reasons: list[str]) -> str:
    for stage in REASON_ORDER:
        for reason in reasons:
            if reason == stage or reason.startswith(stage + ":"):
                return reason
    return reasons[0] if reasons else ""
