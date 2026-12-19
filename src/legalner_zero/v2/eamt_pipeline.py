"""Stage 3 inference-time Entity-Aware MT (EA-MT) v2 pipeline (MT-1..MT-4).

Builds on v1 `hymt2_demo.py` and the Tier 1 Entity-Aware MBR / Cổng v2 design
from `ext/mt-mbr-chunk` (`mt_mbr_chunk.py`) for frozen HY-MT2-1.8B A1 weights:

- MT-1: v1 Otter B NER + 24 static glossary + Greedy HY_TERMS + Cổng v1
- MT-2: NER v2 (M1-full / M1-case-aug) + Glossary 365 + Greedy HY_TERMS + Cổng v2
- MT-3: MT-2 + selective Entity-Aware MBR 1x9 + Cổng v2
- MT-4: MT-3 + Document Entity Table canonical locking + Document-Consistent MBR 1x9 + Cổng v2
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata
from typing import Iterable, Mapping

from legalner_zero.hymt2_demo import (
    DOC_CODE_RE,
    GlossaryEntry,
    HY_ASSISTANT,
    HY_BOS,
    HY_USER,
    LEAKED_MARKER_RE,
    LEADING_LIST_MARKER_RE,
    VI_DIACRITIC_WORD_RE,
    _clean_van_ban_span,
    _extract_expected_numbers,
    _has_repetition_loop,
    _is_prime_minister_context,
    _number_present_in_en,
    build_hy_terms_prompt,
    filter_entities_for_hints,
    is_hint_satisfied,
    normalize_doc_code_en,
    normalize_en_match,
    select_hints_for_retranslation,
    strip_leading_title,
    validate_retranslation,
)

# Full Vietnamese old-vs-new tone placement normalization (covers uỷ->ủy, hoá->hóa, toà->tòa, thuỷ->thủy, etc.)
_VI_TONE_NORMALIZATIONS_V2: tuple[tuple[str, str], ...] = (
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


def normalize_vi_key(text: str) -> str:
    """Normalize Vietnamese text for v2 glossary & Document Entity Table matching.

    Applies NFC + whitespace collapse + casefold + punctuation spacing cleanup
    (removing spaces before `, . ; : )` and after `(`) + all 15 old/new tone
    placement pairs (including `uỷ` -> `ủy` and `hoá` -> `hóa`).
    """
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _SPACE_AFTER_OPEN_PAREN_RE.sub(r"\1", s)
    for old, new in _VI_TONE_NORMALIZATIONS_V2:
        s = s.replace(old, new)
    return s

# Exact VLSP HY A1 plain translation prompt (from VLSP s04_prompt.py).
HY_DEFAULT_TEMPLATE = (
    "Translate the following text into English. Note that you should only output the "
    "translated result without any additional explanation:\n\n{src}"
)

# Extended Vietnamese legal document code regex: matches both year-bearing codes
# (e.g. 117/2015/NĐ-CP) and yearless directive/resolution codes (e.g. 11/CT-TTg, 26-NQ/TW).
DOC_CODE_V2_RE = re.compile(
    r"\b\d{1,4}(?:/\d{2,4})?[/-][A-ZĐa-zđ]{1,6}(?:[/-][A-ZĐa-zđ0-9]{1,8})+\b"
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
    "NHNN": ("ngân hàng nhà nước",),
}

_PLURALIZABLE_HEAD_NOUNS = {
    "agency": r"agenc(?:y|ies)",
    "agencies": r"agenc(?:y|ies)",
    "authority": r"authorit(?:y|ies)",
    "authorities": r"authorit(?:y|ies)",
    "bank": r"banks?",
    "banks": r"banks?",
    "board": r"boards?",
    "boards": r"boards?",
    "branch": r"branch(?:es)?",
    "branches": r"branch(?:es)?",
    "bureau": r"bureaus?",
    "bureaus": r"bureaus?",
    "center": r"cent(?:er|re)s?",
    "centers": r"cent(?:er|re)s?",
    "centre": r"cent(?:er|re)s?",
    "centres": r"cent(?:er|re)s?",
    "committee": r"committees?",
    "committees": r"committees?",
    "council": r"councils?",
    "councils": r"councils?",
    "court": r"courts?",
    "courts": r"courts?",
    "department": r"departments?",
    "departments": r"departments?",
    "directorate": r"directorates?",
    "directorates": r"directorates?",
    "institute": r"institutes?",
    "institutes": r"institutes?",
    "ministry": r"ministr(?:y|ies)",
    "ministries": r"ministr(?:y|ies)",
    "office": r"offices?",
    "offices": r"offices?",
    "procuracy": r"procurac(?:y|ies)",
    "procuracies": r"procurac(?:y|ies)",
    "unit": r"units?",
    "units": r"units?",
}

_STOPWORDS_EN = frozenset(
    {"the", "of", "and", "or", "in", "on", "to", "for", "a", "an", "by", "at", "with"}
)

EAMT_CONFIGS = ("MT-1", "MT-2", "MT-3", "MT-4")


# ---------------------------------------------------------------------------
# Pure-Python sentence-level chrF (Popovic 2015) and MBR utilities
# ---------------------------------------------------------------------------


def build_hy_default_prompt(source_text: str) -> tuple[str, str]:
    user_prompt = HY_DEFAULT_TEMPLATE.format(src=source_text)
    chat_prompt = f"{HY_BOS}{HY_USER}{user_prompt}{HY_ASSISTANT}"
    return user_prompt, chat_prompt


def _char_ngrams(text: str, n: int) -> Counter[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < n:
        return Counter()
    return Counter(compact[i : i + n] for i in range(len(compact) - n + 1))


def sentence_chrf(hyp: str, ref: str, *, char_order: int = 6, beta: float = 2.0) -> float:
    """Compute sentence-level chrF (0..100) using Popovic (2015) character 1..6-grams."""
    hyp_s = hyp.strip()
    ref_s = ref.strip()
    if not hyp_s and not ref_s:
        return 100.0
    if not hyp_s or not ref_s:
        return 0.0

    prec_sum = 0.0
    rec_sum = 0.0
    used_orders = 0
    for n in range(1, char_order + 1):
        h_ng = _char_ngrams(hyp_s, n)
        r_ng = _char_ngrams(ref_s, n)
        h_tot = sum(h_ng.values())
        r_tot = sum(r_ng.values())
        if h_tot == 0 and r_tot == 0:
            continue
        overlap = sum((h_ng & r_ng).values())
        prec = (overlap / h_tot) if h_tot > 0 else 0.0
        rec = (overlap / r_tot) if r_tot > 0 else 0.0
        prec_sum += prec
        rec_sum += rec
        used_orders += 1

    if used_orders == 0:
        return 0.0
    avg_p = prec_sum / used_orders
    avg_r = rec_sum / used_orders
    if avg_p == 0.0 and avg_r == 0.0:
        return 0.0
    beta2 = beta * beta
    return 100.0 * (1.0 + beta2) * avg_p * avg_r / (beta2 * avg_p + avg_r)


def compute_mbr_chrf(candidates: list[str]) -> list[float]:
    """Compute mean pairwise chrF utility for each candidate in the pool."""
    n = len(candidates)
    if n == 0:
        return []
    if n == 1:
        return [100.0]
    scores: list[float] = []
    for i in range(n):
        total = 0.0
        for j in range(n):
            if i != j:
                total += sentence_chrf(candidates[i], candidates[j])
        scores.append(total / (n - 1))
    return scores


# ---------------------------------------------------------------------------
# V2 Glossary (365 pairs) & Document Entity Table memory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V2GlossaryEntry:
    vi: str
    label: str
    preferred_en: str
    en_alternatives: tuple[str, ...]
    frequency: int = 1
    en_kind: str = "translation"


def _expand_leading_acronym(norm_vi: str) -> list[str]:
    parts = norm_vi.split(" ", 1)
    head = parts[0].upper()
    if head not in STANDARD_VI_ACRONYMS:
        return []
    rest = parts[1] if len(parts) > 1 else ""
    return [f"{full} {rest}".strip() if rest else full for full in STANDARD_VI_ACRONYMS[head]]


def load_v2_glossary(path: Path) -> dict[tuple[str, str], V2GlossaryEntry]:
    """Load dynamic_glossary_clean.jsonl into a deterministic `(norm_vi, label)` index.

    Preserves the top preferred EN translation for prompting (`preferred_en`) AND keeps
    all clean glossary alternatives (`en_alternatives`) for segment-level satisfaction checks.
    """
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    return build_v2_glossary_index(rows)


def build_v2_glossary_index(rows: Iterable[Mapping]) -> dict[tuple[str, str], V2GlossaryEntry]:
    grouped: dict[tuple[str, str], list[Mapping]] = defaultdict(list)
    for row in rows:
        label = str(row.get("label") or "CO_QUAN").strip()
        if row.get("en_kind", "translation") != "translation":
            continue
        vi = str(row["vi"]).strip()
        en = str(row["en"]).strip()
        if not vi or not en:
            continue
        surfaces = {vi}
        for v in row.get("vi_variants") or []:
            vs = str(v).strip()
            if vs:
                surfaces.add(vs)
        for surf in surfaces:
            grouped[(normalize_vi_key(surf), label)].append(row)

    index: dict[tuple[str, str], V2GlossaryEntry] = {}
    for key, items in grouped.items():
        ranked = sorted(
            items,
            key=lambda x: (
                0 if x.get("preferred") else 1,
                -int(x.get("frequency", 1)),
                str(x.get("en", "")),
            ),
        )
        top = ranked[0]
        seen_norm: set[str] = set()
        alts: list[str] = []
        for item in ranked:
            en_s = str(item["en"]).strip()
            en_n = normalize_en_match(en_s)
            if en_n and en_n not in seen_norm:
                seen_norm.add(en_n)
                alts.append(en_s)
        index[key] = V2GlossaryEntry(
            vi=str(top["vi"]).strip(),
            label=key[1],
            preferred_en=alts[0],
            en_alternatives=tuple(alts),
            frequency=int(top.get("frequency", 1)),
            en_kind=str(top.get("en_kind", "translation")),
        )
    return index


def lookup_v2_glossary(
    glossary_v2: Mapping[tuple[str, str], V2GlossaryEntry],
    text: str,
    label: str,
) -> tuple[V2GlossaryEntry | None, str]:
    nk = normalize_vi_key(text)
    if (nk, label) in glossary_v2:
        return glossary_v2[(nk, label)], "glossary_exact"
    for expanded in _expand_leading_acronym(nk):
        if (expanded, label) in glossary_v2:
            return glossary_v2[(expanded, label)], "glossary_via_standard_acronym"
    return None, ""


@dataclass(frozen=True)
class DocLockedEntity:
    doc_id: str
    canonical_vi: str
    label: str
    locked_en: str
    match_source: str
    count: int
    variants: tuple[str, ...]
    linked_acronyms: tuple[str, ...]


class DocumentEntityMemory:
    """Document-level canonical entity memory built from T61 Document Entity Table."""

    def __init__(self, rows: Iterable[Mapping]) -> None:
        self._by_doc_key: dict[tuple[str, str, str], DocLockedEntity] = {}
        self._docs: set[str] = set()
        for row in rows:
            doc_id = str(row["doc_id"]).strip()
            label = str(row["label"]).strip()
            canonical_vi = str(row["canonical_vi"]).strip()
            locked_en = str(row.get("locked_en") or "").strip()
            match_source = str(row.get("match_source") or "unmatched").strip()
            count = int(row.get("count", 1))
            variants = tuple(str(v).strip() for v in (row.get("variants") or [canonical_vi]) if str(v).strip())
            acronyms = tuple(str(a).strip() for a in (row.get("linked_acronyms") or []) if str(a).strip())
            entry = DocLockedEntity(
                doc_id=doc_id,
                canonical_vi=canonical_vi,
                label=label,
                locked_en=locked_en,
                match_source=match_source,
                count=count,
                variants=variants,
                linked_acronyms=acronyms,
            )
            self._docs.add(doc_id)
            for surf in (canonical_vi, *variants, *acronyms):
                nk = normalize_vi_key(surf)
                if nk:
                    self._by_doc_key[(doc_id, nk, label)] = entry

    @classmethod
    def from_jsonl(cls, path: Path) -> "DocumentEntityMemory":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        return cls(rows)

    def lookup(self, doc_id: str, span_text: str, label: str) -> DocLockedEntity | None:
        nk = normalize_vi_key(span_text)
        hit = self._by_doc_key.get((doc_id, nk, label))
        if hit is not None:
            return hit
        for expanded in _expand_leading_acronym(nk):
            hit = self._by_doc_key.get((doc_id, expanded, label))
            if hit is not None:
                return hit
        return None


# ---------------------------------------------------------------------------
# Cổng v2: upgraded entity matching, short repetition guard, and preservation gate
# ---------------------------------------------------------------------------


def extract_doc_codes_v2(text: str) -> list[str]:
    """Extract Vietnamese legal document codes (both year-bearing and yearless)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for regex in (DOC_CODE_RE, DOC_CODE_V2_RE):
        for m in regex.finditer(text):
            code = m.group(0)
            key = normalize_doc_code_en(code).lower()
            if key not in seen:
                seen.add(key)
                ordered.append(code)
    return ordered


def _build_flexible_agency_regex(phrase: str) -> re.Pattern[str]:
    """Allow optional 'the' and mid-phrase singular/plural inflection on institutional head nouns."""
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", phrase.lower())
        if t != "the"
    ]
    if not tokens:
        return re.compile(re.escape(phrase), re.IGNORECASE)

    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        is_last = idx == len(tokens) - 1
        if tok in _PLURALIZABLE_HEAD_NOUNS:
            tok_pat = _PLURALIZABLE_HEAD_NOUNS[tok]
        else:
            tok_pat = re.escape(tok).replace(r"\-", r"[-\s]")
            if is_last and re.search(r"[a-z]$", tok) and not tok.endswith("s"):
                tok_pat += r"s?"
        parts.append(tok_pat)

    body = r"(?:\s+the)?\s+".join(parts)
    return re.compile(rf"(?<![a-z0-9])(?:the\s+)?{body}(?![a-z0-9])", re.IGNORECASE)


def _hint_candidate_patterns_v2(hint: dict, *, strict_single_target: bool = False) -> list[re.Pattern[str]]:
    raw_targets = [hint["en"]]
    if not strict_single_target:
        for alt in hint.get("en_alternatives") or []:
            if alt not in raw_targets:
                raw_targets.append(alt)

    titles = [normalize_vi_key(t) for t in hint.get("stripped_titles") or []]
    variants: list[str] = []
    for target in raw_targets:
        en_norm = normalize_en_match(target)
        if en_norm and en_norm not in variants:
            variants.append(en_norm)
        if "bộ trưởng" in titles and en_norm.startswith("ministry of "):
            minister_var = "minister of " + en_norm[len("ministry of ") :]
            if minister_var not in variants:
                variants.append(minister_var)

    patterns: list[re.Pattern[str]] = []
    is_code_hint = hint.get("hint_kind") == "doc_code" or (
        hint["label"] == "VAN_BAN" and bool(extract_doc_codes_v2(hint["en"])) and len(hint["en"].split()) == 1
    )
    for var in variants:
        if is_code_hint:
            pat = re.escape(var).replace("d", "[dđ]")
            patterns.append(re.compile(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", re.IGNORECASE))
        else:
            patterns.append(_build_flexible_agency_regex(var))
    return patterns


def is_hint_satisfied_v2(
    hint: dict,
    english_text: str,
    *,
    strict_single_target: bool = False,
) -> bool:
    norm_en = normalize_en_match(english_text)
    return any(
        pat.search(norm_en) is not None
        for pat in _hint_candidate_patterns_v2(hint, strict_single_target=strict_single_target)
    )


def has_short_repetition_loop(text: str) -> bool:
    """Detect degenerate consecutive repetitions (2-4 word loops in ALL-CAPS/titles + 5-8 word loops)."""
    if _has_repetition_loop(text):
        return True

    raw_words = re.findall(r"[A-Za-z0-9]+", text)
    if len(raw_words) < 4:
        return False
    lower_words = [w.lower() for w in raw_words]

    # 1. Immediate 2-3 word ALL-CAPS repetition (e.g. 'DEPUTY GENERAL DEPUTY GENERAL').
    for n in (2, 3):
        for i in range(0, len(raw_words) - 2 * n + 1):
            a_raw = raw_words[i : i + n]
            b_raw = raw_words[i + n : i + 2 * n]
            a_low = lower_words[i : i + n]
            b_low = lower_words[i + n : i + 2 * n]
            if a_low != b_low:
                continue
            if all(w in _STOPWORDS_EN or w.isdigit() for w in a_low):
                continue
            if all(w.isupper() and len(w) >= 2 for w in a_raw + b_raw):
                return True

    # 2. Immediate 3x repetition of any 2-4 word phrase (case-insensitive).
    for n in (2, 3, 4):
        for i in range(0, len(lower_words) - 3 * n + 1):
            chunk = lower_words[i : i + n]
            if all(w in _STOPWORDS_EN or w.isdigit() for w in chunk):
                continue
            if lower_words[i + n : i + 2 * n] == chunk and lower_words[i + 2 * n : i + 3 * n] == chunk:
                return True

    return False


def validate_retranslation_v2(
    *,
    source_vi: str,
    baseline_en: str,
    candidate_en: str,
    accepted_hints: list[dict],
    unsatisfied_hints: list[dict],
    eos: bool = True,
    strict_single_target: bool = False,
) -> dict:
    """Upgraded Cổng v2 preservation gate (short-repetition guard, flexible matching, codes, numbers, structure)."""
    cand = candidate_en.strip()
    base = baseline_en.strip()
    checks: dict[str, bool] = {}
    failures: list[str] = []

    checks["non_empty"] = bool(cand)
    if not checks["non_empty"]:
        failures.append("empty_output")

    checks["clean_eos"] = bool(eos)
    if not checks["clean_eos"]:
        failures.append("truncated_no_eos")

    checks["no_leaked_markers"] = LEAKED_MARKER_RE.search(cand) is None
    if not checks["no_leaked_markers"]:
        failures.append("leaked_internal_marker_or_fffd")

    checks["no_repetition_loop"] = not has_short_repetition_loop(cand)
    if not checks["no_repetition_loop"]:
        failures.append("repetition_loop_detected")

    fixed_hints = [
        h for h in unsatisfied_hints
        if is_hint_satisfied_v2(h, cand, strict_single_target=strict_single_target)
    ]
    checks["target_entity_fixed"] = bool(fixed_hints)
    if not checks["target_entity_fixed"]:
        failures.append("target_entity_not_fixed")

    previously_ok = [
        h for h in accepted_hints
        if is_hint_satisfied_v2(h, base, strict_single_target=strict_single_target)
    ]
    regressed = [
        h for h in previously_ok
        if not is_hint_satisfied_v2(h, cand, strict_single_target=strict_single_target)
    ]
    checks["no_hint_regression"] = not regressed
    if regressed:
        failures.append("hint_regression:" + ",".join(h["vi"] for h in regressed))

    # Document codes preservation (both year-bearing and yearless codes).
    en_norm = normalize_en_match(cand)
    source_codes = extract_doc_codes_v2(source_vi)
    missing_codes = []
    for code in source_codes:
        code_en = normalize_doc_code_en(code).lower()
        pat = re.escape(code_en).replace("d", "[dđ]")
        if re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", en_norm) is None:
            missing_codes.append(code)
    checks["doc_codes_preserved"] = not missing_codes
    if missing_codes:
        failures.append("missing_doc_codes:" + ",".join(sorted(set(missing_codes))))

    # Numbers preservation (excluding numbers inside doc codes, with VI date-month awareness).
    src_no_codes = DOC_CODE_V2_RE.sub(" ", DOC_CODE_RE.sub(" ", source_vi))
    expected_nums, month_values = _extract_expected_numbers(src_no_codes)
    en_no_codes = DOC_CODE_V2_RE.sub(" ", DOC_CODE_RE.sub(" ", en_norm))
    missing_nums = [
        num for num in expected_nums if not _number_present_in_en(num, en_no_codes, month_values)
    ]
    checks["numbers_preserved"] = not missing_nums
    if missing_nums:
        failures.append("missing_numbers:" + ",".join(sorted(set(missing_nums))))

    # Structure preservation: leading list/clause marker + length ratio + Vietnamese residue.
    src_marker = LEADING_LIST_MARKER_RE.match(source_vi)
    marker_ok = True
    if src_marker:
        cand_marker = LEADING_LIST_MARKER_RE.match(cand)
        if cand_marker is None:
            marker_ok = False
        elif src_marker.group(1) is not None and cand_marker.group(1) is None:
            marker_ok = False
        elif src_marker.group(2) is not None:
            s_num = re.sub(r"\D+", "", src_marker.group(2))
            c_num = re.sub(r"\D+", "", cand_marker.group(2) or "")
            if s_num != c_num:
                marker_ok = False
    checks["leading_marker_preserved"] = marker_ok
    if not marker_ok:
        failures.append("leading_marker_lost")

    base_len = max(1, len(base))
    ratio = len(cand) / base_len
    lo, hi = (0.35, 3.0) if base_len < 60 else (0.45, 2.2)
    checks["length_ratio_ok"] = lo <= ratio <= hi
    if not checks["length_ratio_ok"]:
        failures.append(f"length_ratio_out_of_bounds:{ratio:.2f}")

    base_vi_words = len(VI_DIACRITIC_WORD_RE.findall(base))
    cand_vi_words = len(VI_DIACRITIC_WORD_RE.findall(cand))
    checks["no_new_vietnamese_residue"] = cand_vi_words <= base_vi_words + 1
    if not checks["no_new_vietnamese_residue"]:
        failures.append(f"vietnamese_residue:{cand_vi_words}_vs_base_{base_vi_words}")

    return {
        "accepted": not failures,
        "checks": checks,
        "failures": failures,
        "fixed_hints": [{"label": h["label"], "vi": h["vi"], "en": h["en"]} for h in fixed_hints],
        "fixed_ratio": (len(fixed_hints) / len(unsatisfied_hints)) if unsatisfied_hints else 1.0,
        "length_ratio": round(ratio, 3),
    }


# ---------------------------------------------------------------------------
# Hint filtering & prompt planning for MT-2/MT-3 (v2) and MT-4 (doc-locked)
# ---------------------------------------------------------------------------


def _is_minister_context(source_text: str, span_start: int) -> bool:
    before = normalize_vi_key(source_text[: max(0, span_start)])
    return before.endswith("bộ trưởng") or before.endswith("thứ trưởng")


def filter_entities_for_hints_v2(
    *,
    source_text: str,
    entities: list[dict],
    glossary_v2: Mapping[tuple[str, str], V2GlossaryEntry],
    doc_id: str | None = None,
    doc_memory: DocumentEntityMemory | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build auditable v2 entity translation/code hints from NER v2 predictions.

    When `doc_memory` and `doc_id` are provided (MT-4), locks each entity to its
    single canonical `locked_en` from the T61 Document Entity Table (strict mode).
    """
    accepted: list[dict] = []
    seen_hints: set[tuple[str, str, str]] = set()
    decisions: list[dict] = []
    norm_source = normalize_vi_key(source_text)

    def add_hint(hint: dict) -> None:
        key = (hint["label"], normalize_vi_key(hint["vi"]), normalize_en_match(hint["en"]))
        if key not in seen_hints:
            seen_hints.add(key)
            accepted.append(hint)

    for ent in entities:
        label = str(ent.get("label") or "")
        start = int(ent.get("start", 0))
        end = int(ent.get("end", 0))
        raw_text = str(ent.get("text") or source_text[start:end])

        if label == "CO_QUAN":
            cleaned, titles = strip_leading_title(raw_text)
            effective_titles = list(titles)
            if not any(normalize_vi_key(t) == "bộ trưởng" for t in effective_titles) and _is_minister_context(
                source_text, start
            ):
                effective_titles.append("Bộ trưởng")
            # Guard: never inject Chính phủ -> Government inside 'Thủ tướng Chính phủ'.
            if normalize_vi_key(cleaned) == "chính phủ" and (
                any(normalize_vi_key(t) == "thủ tướng" for t in titles)
                or _is_prime_minister_context(source_text, start)
            ):
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "rejected",
                        "reason": "prime_minister_guard",
                        "stripped_titles": titles,
                        "cleaned_text": cleaned,
                    }
                )
                continue

            # MT-4 Document Entity Table priority lookup
            if doc_memory is not None and doc_id:
                doc_ent = doc_memory.lookup(doc_id, cleaned, "CO_QUAN") or doc_memory.lookup(doc_id, raw_text, "CO_QUAN")
                if doc_ent is not None and doc_ent.locked_en:
                    hint = {
                        "label": "CO_QUAN",
                        "vi": raw_text if not titles else cleaned,
                        "canonical_vi": doc_ent.canonical_vi,
                        "en": doc_ent.locked_en,
                        "en_alternatives": [doc_ent.locked_en],
                        "raw_span": raw_text,
                        "stripped_titles": effective_titles,
                        "from_compound": False,
                        "doc_locked": True,
                        "doc_count": doc_ent.count,
                        "hint_kind": "doc_table_locked",
                    }
                    add_hint(hint)
                    decisions.append(
                        {
                            "label": label,
                            "raw_text": raw_text,
                            "start": start,
                            "end": end,
                            "status": "accepted",
                            "reason": f"doc_table:{doc_ent.match_source}",
                            "stripped_titles": titles,
                            "cleaned_text": cleaned,
                            "emitted": [{"vi": hint["vi"], "en": hint["en"]}],
                        }
                    )
                    continue

            gl_entry, reason = lookup_v2_glossary(glossary_v2, cleaned, "CO_QUAN")
            if gl_entry is not None:
                hint = {
                    "label": "CO_QUAN",
                    "vi": cleaned if cleaned else gl_entry.vi,
                    "canonical_vi": gl_entry.vi,
                    "en": gl_entry.preferred_en,
                    "en_alternatives": list(gl_entry.en_alternatives),
                    "raw_span": raw_text,
                    "stripped_titles": effective_titles,
                    "from_compound": False,
                    "doc_locked": False,
                    "hint_kind": "glossary_translation",
                }
                add_hint(hint)
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "accepted",
                        "reason": f"{reason}_after_title_strip" if titles else reason,
                        "stripped_titles": titles,
                        "cleaned_text": cleaned,
                        "emitted": [{"vi": hint["vi"], "en": hint["en"]}],
                    }
                )
                continue

            # Compound agency span joined by ' - '
            if " - " in cleaned:
                parts = [p.strip() for p in re.split(r"\s+-\s+", cleaned) if p.strip()]
                matched_parts: list[tuple[V2GlossaryEntry, list[str], str]] = []
                all_ok = len(parts) >= 2
                for part in parts:
                    p_clean, p_titles = strip_leading_title(part)
                    p_entry, _ = lookup_v2_glossary(glossary_v2, p_clean, "CO_QUAN")
                    if p_entry is None:
                        all_ok = False
                        break
                    matched_parts.append((p_entry, p_titles, p_clean))
                if all_ok:
                    emitted = []
                    for p_entry, p_titles, p_clean in matched_parts:
                        if normalize_vi_key(p_entry.vi) == "chính phủ" and any(
                            normalize_vi_key(t) == "thủ tướng" for t in p_titles
                        ):
                            continue
                        add_hint(
                            {
                                "label": "CO_QUAN",
                                "vi": p_clean,
                                "canonical_vi": p_entry.vi,
                                "en": p_entry.preferred_en,
                                "en_alternatives": list(p_entry.en_alternatives),
                                "raw_span": raw_text,
                                "stripped_titles": titles + p_titles,
                                "from_compound": True,
                                "doc_locked": False,
                                "hint_kind": "glossary_translation",
                            }
                        )
                        emitted.append({"vi": p_clean, "en": p_entry.preferred_en})
                    decisions.append(
                        {
                            "label": label,
                            "raw_text": raw_text,
                            "start": start,
                            "end": end,
                            "status": "accepted",
                            "reason": "compound_split_all_matched",
                            "stripped_titles": titles,
                            "cleaned_text": cleaned,
                            "emitted": emitted,
                        }
                    )
                    continue

            decisions.append(
                {
                    "label": label,
                    "raw_text": raw_text,
                    "start": start,
                    "end": end,
                    "status": "rejected",
                    "reason": "not_in_glossary",
                    "stripped_titles": titles,
                    "cleaned_text": cleaned,
                }
            )
            continue

        if label == "VAN_BAN":
            cleaned = _clean_van_ban_span(raw_text)
            if not cleaned or normalize_vi_key(cleaned) not in norm_source:
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "rejected",
                        "reason": "cleaned_not_in_source",
                        "cleaned_text": cleaned,
                    }
                )
                continue

            emitted: list[dict] = []
            reasons: list[str] = []

            # 1) Document Entity Table locked VAN_BAN translation (MT-4) or glossary VAN_BAN translation (MT-2/3)
            if doc_memory is not None and doc_id:
                doc_ent = doc_memory.lookup(doc_id, cleaned, "VAN_BAN") or doc_memory.lookup(doc_id, raw_text, "VAN_BAN")
                if doc_ent is not None and doc_ent.locked_en and doc_ent.match_source != "code_anchor":
                    add_hint(
                        {
                            "label": "VAN_BAN",
                            "vi": cleaned,
                            "canonical_vi": doc_ent.canonical_vi,
                            "en": doc_ent.locked_en,
                            "en_alternatives": [doc_ent.locked_en],
                            "raw_span": raw_text,
                            "cleaned_text": cleaned,
                            "stripped_titles": [],
                            "from_compound": False,
                            "doc_locked": True,
                            "doc_count": doc_ent.count,
                            "hint_kind": "doc_table_locked",
                        }
                    )
                    emitted.append({"vi": cleaned, "en": doc_ent.locked_en})
                    reasons.append(f"doc_table:{doc_ent.match_source}")
            if not emitted:
                gl_entry, gl_reason = lookup_v2_glossary(glossary_v2, cleaned, "VAN_BAN")
                if gl_entry is not None:
                    add_hint(
                        {
                            "label": "VAN_BAN",
                            "vi": cleaned,
                            "canonical_vi": gl_entry.vi,
                            "en": gl_entry.preferred_en,
                            "en_alternatives": list(gl_entry.en_alternatives),
                            "raw_span": raw_text,
                            "cleaned_text": cleaned,
                            "stripped_titles": [],
                            "from_compound": False,
                            "doc_locked": False,
                            "hint_kind": "glossary_translation",
                        }
                    )
                    emitted.append({"vi": cleaned, "en": gl_entry.preferred_en})
                    reasons.append(gl_reason)

            # 2) Always anchor legal document codes if present
            codes = extract_doc_codes_v2(cleaned)
            for code in codes:
                code_en = normalize_doc_code_en(code)
                add_hint(
                    {
                        "label": "VAN_BAN",
                        "vi": code,
                        "canonical_vi": code,
                        "en": code_en,
                        "en_alternatives": [code_en],
                        "raw_span": raw_text,
                        "cleaned_text": cleaned,
                        "stripped_titles": [],
                        "from_compound": False,
                        "doc_locked": bool(doc_memory is not None and doc_id),
                        "hint_kind": "doc_code",
                    }
                )
                emitted.append({"vi": code, "en": code_en})
            if codes:
                reasons.append("doc_code_extracted")

            if emitted:
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "accepted",
                        "reason": "+".join(reasons),
                        "cleaned_text": cleaned,
                        "emitted": emitted,
                    }
                )
            else:
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "rejected",
                        "reason": "no_glossary_or_doc_code",
                        "cleaned_text": cleaned,
                    }
                )
            continue

        decisions.append(
            {
                "label": label,
                "raw_text": raw_text,
                "start": start,
                "end": end,
                "status": "rejected",
                "reason": "unknown_label",
            }
        )

    return accepted, decisions


def select_hints_for_retranslation_v2(
    accepted_hints: list[dict],
    baseline_en: str,
    *,
    strict_single_target: bool = False,
    include_all_doc_locked_on_trigger: bool = False,
) -> tuple[bool, list[dict], list[dict]]:
    """Selective trigger check: re-translate ONLY when >=1 hint is unsatisfied/inconsistent in baseline_en."""
    unsatisfied = [
        h for h in accepted_hints
        if not is_hint_satisfied_v2(h, baseline_en, strict_single_target=strict_single_target)
    ]
    if not unsatisfied:
        return False, [], []

    prompt_hints: list[dict] = []
    seen: set[tuple[str, str]] = set()
    extras = [h for h in accepted_hints if h["label"] == "VAN_BAN"]
    if include_all_doc_locked_on_trigger:
        extras = [h for h in accepted_hints if h.get("doc_locked")] + extras

    for h in unsatisfied + extras:
        key = (normalize_vi_key(h["vi"]), normalize_en_match(h["en"]))
        if key not in seen:
            seen.add(key)
            prompt_hints.append(h)
    return True, unsatisfied, prompt_hints


# ---------------------------------------------------------------------------
# MBR selectors: MT-3 (Entity-Aware MBR 1x9) & MT-4 (Document-Consistent MBR 1x9)
# ---------------------------------------------------------------------------


def select_entity_aware_mbr(
    *,
    source_vi: str,
    baseline_en: str,
    candidates: list[dict],
    accepted_hints: list[dict],
    unsatisfied_hints: list[dict],
    lambda_fix: float = 15.0,
    lambda_base: float = 0.15,
    lambda_doc: float = 0.0,
    strict_single_target: bool = False,
) -> dict:
    """Select best re-translation from a 1x9 pool via Entity-Aware / Document-Consistent MBR + Cổng v2.

    Candidate 0 is conventionally the greedy HY_TERMS output (strict '>' preserves greedy on ties).
    When `lambda_doc > 0` (MT-4), adds `lambda_doc * doc_consistency_ratio` rewarding candidates
    that preserve every document-table-locked canonical translation in the segment.
    """
    if not candidates:
        return {
            "decision": "rejected_fallback",
            "final_en": baseline_en,
            "selected_index": -1,
            "selected_mode": "baseline",
            "selected_utility": None,
            "selected_mbr_chrf": None,
            "valid_count": 0,
            "candidates": [],
        }

    texts = [str(c.get("text") or "").strip() for c in candidates]
    mbr_scores = compute_mbr_chrf(texts)
    doc_locked_hints = [h for h in accepted_hints if h.get("doc_locked")]

    scored: list[dict] = []
    best_idx = -1
    best_utility = -1e9

    for idx, cand in enumerate(candidates):
        txt = texts[idx]
        val = validate_retranslation_v2(
            source_vi=source_vi,
            baseline_en=baseline_en,
            candidate_en=txt,
            accepted_hints=accepted_hints,
            unsatisfied_hints=unsatisfied_hints,
            eos=bool(cand.get("eos", True)),
            strict_single_target=strict_single_target,
        )
        base_chrf = sentence_chrf(txt, baseline_en) if baseline_en.strip() else 0.0
        fix_ratio = float(val["fixed_ratio"])
        if doc_locked_hints:
            doc_hits = sum(
                1 for h in doc_locked_hints if is_hint_satisfied_v2(h, txt, strict_single_target=True)
            )
            doc_ratio = doc_hits / len(doc_locked_hints)
        else:
            doc_ratio = fix_ratio

        utility = (
            mbr_scores[idx]
            + lambda_fix * fix_ratio
            + lambda_doc * doc_ratio
            + lambda_base * base_chrf
        )

        entry = {
            "index": idx,
            "mode": str(cand.get("mode") or f"cand_{idx}"),
            "seed": cand.get("seed"),
            "text": txt,
            "eos": bool(cand.get("eos", True)),
            "mbr_chrf": round(mbr_scores[idx], 3),
            "chrf_to_baseline": round(base_chrf, 3),
            "fixed_ratio": round(fix_ratio, 3),
            "doc_consistency_ratio": round(doc_ratio, 3),
            "utility": round(utility, 3),
            "accepted": val["accepted"],
            "failures": val["failures"],
            "fixed_hints": val["fixed_hints"],
        }
        scored.append(entry)

        if val["accepted"] and utility > best_utility:
            best_utility = utility
            best_idx = idx

    valid_count = sum(1 for s in scored if s["accepted"])
    if best_idx >= 0:
        return {
            "decision": "accepted_doc_mbr" if lambda_doc > 0 else "accepted_mbr",
            "final_en": texts[best_idx],
            "selected_index": best_idx,
            "selected_mode": scored[best_idx]["mode"],
            "selected_utility": scored[best_idx]["utility"],
            "selected_mbr_chrf": scored[best_idx]["mbr_chrf"],
            "selected_doc_consistency_ratio": scored[best_idx]["doc_consistency_ratio"],
            "valid_count": valid_count,
            "candidates": scored,
        }

    return {
        "decision": "rejected_fallback",
        "final_en": baseline_en,
        "selected_index": -1,
        "selected_mode": "baseline",
        "selected_utility": None,
        "selected_mbr_chrf": None,
        "selected_doc_consistency_ratio": None,
        "valid_count": 0,
        "candidates": scored,
    }


# ---------------------------------------------------------------------------
# Unified planning & evaluation for MT-1..MT-4
# ---------------------------------------------------------------------------


def plan_segment_for_config(
    *,
    config_name: str,
    segment_id: str,
    doc_id: str,
    domain: str,
    source_text: str,
    baseline_en: str,
    v1_entities: list[dict] | None = None,
    v2_entities: list[dict] | None = None,
    glossary_v1: Mapping[str, GlossaryEntry] | None = None,
    glossary_v2: Mapping[tuple[str, str], V2GlossaryEntry] | None = None,
    doc_memory: DocumentEntityMemory | None = None,
) -> dict:
    """Create a deterministic re-translation plan for one segment under MT-1, MT-2, MT-3, or MT-4."""
    if config_name not in EAMT_CONFIGS:
        raise ValueError(f"Unsupported EA-MT config {config_name!r}; expected one of {EAMT_CONFIGS}")

    if config_name == "MT-1":
        if glossary_v1 is None:
            raise ValueError("MT-1 requires v1 static glossary (24 entries)")
        accepted_hints, span_decisions = filter_entities_for_hints(
            domain=domain,
            source_text=source_text,
            pred_b_entities=v1_entities or [],
            glossary_index=dict(glossary_v1),
        )
        should_retranslate, unsatisfied_hints, prompt_hints = select_hints_for_retranslation(
            accepted_hints, baseline_en
        )
        strict_single = False
    else:
        if glossary_v2 is None:
            raise ValueError(f"{config_name} requires v2 clean glossary (365 entries)")
        use_doc = config_name == "MT-4"
        accepted_hints, span_decisions = filter_entities_for_hints_v2(
            source_text=source_text,
            entities=v2_entities or [],
            glossary_v2=glossary_v2,
            doc_id=doc_id if use_doc else None,
            doc_memory=doc_memory if use_doc else None,
        )
        strict_single = use_doc
        should_retranslate, unsatisfied_hints, prompt_hints = select_hints_for_retranslation_v2(
            accepted_hints,
            baseline_en,
            strict_single_target=strict_single,
            include_all_doc_locked_on_trigger=use_doc,
        )

    user_prompt = ""
    chat_prompt = ""
    skip_reason = ""
    if should_retranslate:
        user_prompt, chat_prompt = build_hy_terms_prompt(source_text, prompt_hints)
    elif not accepted_hints:
        skip_reason = "no_valid_hints_after_filter"
    else:
        skip_reason = "baseline_already_satisfies_all_hints"

    return {
        "config": config_name,
        "segment_id": segment_id,
        "doc_id": doc_id,
        "domain": domain,
        "text": source_text,
        "baseline_en": baseline_en,
        "strict_single_target": strict_single,
        "accepted_hints": accepted_hints,
        "unsatisfied_hints": unsatisfied_hints,
        "prompt_hints": prompt_hints,
        "span_decisions": span_decisions,
        "should_retranslate": should_retranslate,
        "skip_reason": skip_reason,
        "user_prompt": user_prompt,
        "chat_prompt": chat_prompt,
    }


def apply_gate_and_select(
    *,
    plan: dict,
    candidates: list[dict],
    lambda_fix: float = 15.0,
    lambda_base: float = 0.15,
    lambda_doc: float = 10.0,
) -> dict:
    """Apply the config-specific preservation gate and MBR selection to generated candidate(s)."""
    cfg = plan["config"]
    base = plan["baseline_en"]
    if not plan["should_retranslate"]:
        return {
            "decision": "skipped",
            "final_en": base,
            "selected_index": -1,
            "selected_mode": "baseline",
            "valid_count": 0,
            "failures": [],
            "fixed_hints": [],
            "candidates": [],
        }

    if cfg == "MT-1":
        cand0 = candidates[0] if candidates else {"text": "", "eos": False, "mode": "greedy"}
        val = validate_retranslation(
            source_vi=plan["text"],
            baseline_en=base,
            candidate_en=str(cand0.get("text") or ""),
            accepted_hints=plan["accepted_hints"],
            unsatisfied_hints=plan["unsatisfied_hints"],
            eos=bool(cand0.get("eos", True)),
        )
        accepted = bool(val["accepted"])
        return {
            "decision": "accepted_greedy" if accepted else "rejected_fallback",
            "final_en": str(cand0.get("text") or "").strip() if accepted else base,
            "selected_index": 0 if accepted else -1,
            "selected_mode": "greedy" if accepted else "baseline",
            "valid_count": 1 if accepted else 0,
            "failures": val["failures"],
            "fixed_hints": val["fixed_hints"],
            "candidates": [
                {
                    "index": 0,
                    "mode": str(cand0.get("mode") or "greedy"),
                    "text": str(cand0.get("text") or "").strip(),
                    "eos": bool(cand0.get("eos", True)),
                    "accepted": accepted,
                    "failures": val["failures"],
                }
            ],
        }

    if cfg == "MT-2":
        cand0 = candidates[0] if candidates else {"text": "", "eos": False, "mode": "greedy"}
        val = validate_retranslation_v2(
            source_vi=plan["text"],
            baseline_en=base,
            candidate_en=str(cand0.get("text") or ""),
            accepted_hints=plan["accepted_hints"],
            unsatisfied_hints=plan["unsatisfied_hints"],
            eos=bool(cand0.get("eos", True)),
            strict_single_target=False,
        )
        accepted = bool(val["accepted"])
        return {
            "decision": "accepted_greedy_v2" if accepted else "rejected_fallback",
            "final_en": str(cand0.get("text") or "").strip() if accepted else base,
            "selected_index": 0 if accepted else -1,
            "selected_mode": "greedy" if accepted else "baseline",
            "valid_count": 1 if accepted else 0,
            "failures": val["failures"],
            "fixed_hints": val["fixed_hints"],
            "candidates": [
                {
                    "index": 0,
                    "mode": str(cand0.get("mode") or "greedy"),
                    "text": str(cand0.get("text") or "").strip(),
                    "eos": bool(cand0.get("eos", True)),
                    "accepted": accepted,
                    "failures": val["failures"],
                }
            ],
        }

    # MT-3 (Entity-Aware MBR 1x9) or MT-4 (Document-Consistent MBR 1x9)
    is_mt4 = cfg == "MT-4"
    res = select_entity_aware_mbr(
        source_vi=plan["text"],
        baseline_en=base,
        candidates=candidates,
        accepted_hints=plan["accepted_hints"],
        unsatisfied_hints=plan["unsatisfied_hints"],
        lambda_fix=lambda_fix,
        lambda_base=lambda_base,
        lambda_doc=lambda_doc if is_mt4 else 0.0,
        strict_single_target=is_mt4,
    )
    selected_entry = res["candidates"][res["selected_index"]] if res["selected_index"] >= 0 else None
    greedy_failures = res["candidates"][0]["failures"] if res["candidates"] else []
    res["failures"] = [] if selected_entry else greedy_failures
    res["fixed_hints"] = selected_entry["fixed_hints"] if selected_entry else []
    return res
