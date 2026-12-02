"""Post-processing NER filter, HY_TERMS prompting, and preservation checks for Hy-MT2 demo.

Implements the T20 + T22 rules on top of Config B NER predictions:
- CO_QUAN: strip leading official titles, split compound spans joined by ' - '
  (requiring all parts to match), guard against 'Thủ tướng Chính phủ', and keep
  only entries matching the locked T22 Vietnamese-English glossary.
- VAN_BAN: disabled on Thu_tuc_to_tung; on Bat_dong_san strip leading clause /
  article prefixes and trailing date / issuer noise, verify source match, and
  emit legal document code preservation hints.
- Re-translate at most once with the VLSP HY_TERMS prompt only when at least one
  filtered hint is not yet satisfied in the original Hy-MT2 translation.
- Accept the re-translation only if target entity hint(s) are fixed and numbers,
  document codes, and basic structure are preserved; otherwise keep the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import re
import unicodedata

# Exact VLSP HY A1 chat template and HY_TERMS prompt (from VLSP s04_prompt.py).
HY_BOS = "<｜hy_begin▁of▁sentence｜>"
HY_USER = "<｜hy_User｜>"
HY_ASSISTANT = "<｜hy_Assistant｜>"
HY_TERMS_TEMPLATE = (
    "Reference the following translations:\n{refs}\n\n"
    "Translate the following text into English. Note that you must ONLY output the "
    "translated result without any additional explanation:\n\n{src}"
)

# Leading role/title prefixes to strip from CO_QUAN spans (longest first).
CO_QUAN_TITLE_PREFIXES = (
    "phó tổng cục trưởng",
    "phó thủ tướng",
    "tổng cục trưởng",
    "thủ tướng",
    "bộ trưởng",
    "thứ trưởng",
    "cục trưởng",
    "vụ trưởng",
    "chủ tịch",
)

# Old vs new Vietnamese tone placement normalizations used for glossary matching.
TONE_REPLACEMENTS = (
    ("toà", "tòa"),
    ("hoà", "hòa"),
    ("khoá", "khóa"),
    ("loạ", "lọa"),
    ("thuỷ", "thủy"),
    ("quý", "quý"),
)

# VAN_BAN boundary cleanup patterns (Bat_dong_san only).
VAN_BAN_ENABLED_DOMAINS = frozenset({"Bat_dong_san"})
VAN_BAN_LEADING_INDEX_RE = re.compile(
    r"^(?:(?:điểm\s+[a-zđ]|khoản\s+\d+[a-z]?|điều\s+\d+[a-z]?|mục\s+\d+[a-z]?|"
    r"chương\s+(?:[ivxlcdm]+|\d+))\s*[,.;:]?\s*)+",
    re.IGNORECASE,
)
VAN_BAN_TRAILING_NOISE_RE = re.compile(
    r"(?:\s+ngày\s+\d{1,2}(?:/\d{1,2}/\d{2,4}|\s+tháng\s+\d{1,2}\s+năm\s+\d{4})"
    r"|\s+của\s+(?:thủ\s+tướng\s+chính\s+phủ|chính\s+phủ|bộ\s+trưởng[^,.;]*|"
    r"bộ\s+[^,.;]*|tổng\s+cục\s+[^,.;]*))+$",
    re.IGNORECASE,
)
DOC_CODE_RE = re.compile(r"\b\d+(?:/\d{2,4})?/[A-Za-zĐđ][A-Za-zĐđ0-9-]*\b")

# Date and number extraction for preservation checks.
VI_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
VI_WORD_DATE_RE = re.compile(
    r"\bngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})\b", re.IGNORECASE
)
VI_MONTH_ONLY_RE = re.compile(r"\btháng\s+(\d{1,2})\s+năm\s+(\d{4})\b", re.IGNORECASE)
NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
LEADING_LIST_MARKER_RE = re.compile(r"^\s*(?:([-*+])\s+|(\d+[.)])\s+|([a-zđ][.)/])\s+)", re.IGNORECASE)
VI_DIACRITIC_WORD_RE = re.compile(
    r"\b[^\W\d_]*[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ][^\W\d_]*\b"
)
LEAKED_MARKER_RE = re.compile(r"\[SEG_|<｜hy_|<\|hy_|\ufffd")

MONTH_NAMES = {
    1: ("january", "jan"),
    2: ("february", "feb"),
    3: ("march", "mar"),
    4: ("april", "apr"),
    5: ("may",),
    6: ("june", "jun"),
    7: ("july", "jul"),
    8: ("august", "aug"),
    9: ("september", "sep", "sept"),
    10: ("october", "oct"),
    11: ("november", "nov"),
    12: ("december", "dec"),
}


@dataclass(frozen=True)
class GlossaryEntry:
    vi: str
    en: str
    vi_variants: tuple[str, ...] = ()
    basis: str = ""


def normalize_vi_key(text: str) -> str:
    """Normalize Vietnamese text for case/tone-insensitive glossary lookup."""
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().lower()
    for old, new in TONE_REPLACEMENTS:
        s = s.replace(old, new)
    return s


def normalize_en_match(text: str) -> str:
    """Normalize English text for robust substring comparison."""
    s = unicodedata.normalize("NFC", text)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def normalize_doc_code_en(code: str) -> str:
    return unicodedata.normalize("NFC", code).replace("Đ", "D").replace("đ", "d")


def load_glossary(path: Path) -> list[GlossaryEntry]:
    entries: list[GlossaryEntry] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        entries.append(
            GlossaryEntry(
                vi=str(row["vi"]).strip(),
                en=str(row["en"]).strip(),
                vi_variants=tuple(str(v).strip() for v in (row.get("vi_variants") or []) if str(v).strip()),
                basis=str(row.get("basis") or ""),
            )
        )
    return entries


def build_glossary_index(entries: list[GlossaryEntry]) -> dict[str, GlossaryEntry]:
    index: dict[str, GlossaryEntry] = {}
    for entry in entries:
        for surface in (entry.vi, *entry.vi_variants):
            key = normalize_vi_key(surface)
            if key in index and index[key].en != entry.en:
                raise ValueError(f"Conflicting glossary entries for key {key!r}")
            index[key] = entry
    return index


def strip_leading_title(span_text: str) -> tuple[str, list[str]]:
    """Strip one or more leading Vietnamese official titles from a CO_QUAN span."""
    current = re.sub(r"\s+", " ", unicodedata.normalize("NFC", span_text)).strip()
    stripped: list[str] = []
    while True:
        low = normalize_vi_key(current)
        matched = None
        for prefix in CO_QUAN_TITLE_PREFIXES:
            if low.startswith(prefix + " "):
                matched = prefix
                break
        if matched is None:
            break
        stripped.append(current[: len(matched)].strip())
        current = current[len(matched) :].lstrip(" ,;:-")
    return current, stripped


def _is_prime_minister_context(source_text: str, span_start: int) -> bool:
    before = normalize_vi_key(source_text[: max(0, span_start)])
    return before.endswith("thủ tướng")


def _clean_van_ban_span(span_text: str) -> str:
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", span_text)).strip(" ,;:")
    cleaned = VAN_BAN_LEADING_INDEX_RE.sub("", cleaned).strip(" ,;:")
    cleaned = VAN_BAN_TRAILING_NOISE_RE.sub("", cleaned).strip(" ,;:")
    return cleaned


def filter_entities_for_hints(
    *,
    domain: str,
    source_text: str,
    pred_b_entities: list[dict],
    glossary_index: dict[str, GlossaryEntry],
) -> tuple[list[dict], list[dict]]:
    """Apply T20 + T22 post-processing rules to raw Config B entity spans.

    Returns `(accepted_hints, span_decisions)` where every raw Config B span has
    an auditable decision record and `accepted_hints` is deduplicated in order.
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

    for ent in pred_b_entities:
        label = str(ent.get("label") or "")
        start = int(ent.get("start", 0))
        end = int(ent.get("end", 0))
        raw_text = str(ent.get("text") or source_text[start:end])

        if label == "CO_QUAN":
            cleaned, titles = strip_leading_title(raw_text)
            key = normalize_vi_key(cleaned)

            if key in glossary_index:
                entry = glossary_index[key]
                # Guard: never inject Chính phủ -> Government inside 'Thủ tướng Chính phủ'.
                if normalize_vi_key(entry.vi) == "chính phủ" and (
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

                hint = {
                    "label": "CO_QUAN",
                    "vi": entry.vi,
                    "en": entry.en,
                    "raw_span": raw_text,
                    "stripped_titles": titles,
                    "from_compound": False,
                }
                add_hint(hint)
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "accepted",
                        "reason": "glossary_exact_after_title_strip" if titles else "glossary_exact",
                        "stripped_titles": titles,
                        "cleaned_text": cleaned,
                        "emitted": [{"vi": entry.vi, "en": entry.en}],
                    }
                )
                continue

            # Compound agency span joined by ' - ' (e.g. 'Tổng cục Thống kê - Bộ Kế hoạch và Đầu tư').
            if " - " in cleaned:
                parts = [p.strip() for p in re.split(r"\s+-\s+", cleaned) if p.strip()]
                matched_parts: list[tuple[GlossaryEntry, list[str]]] = []
                all_ok = len(parts) >= 2
                for part in parts:
                    p_clean, p_titles = strip_leading_title(part)
                    p_entry = glossary_index.get(normalize_vi_key(p_clean))
                    if p_entry is None:
                        all_ok = False
                        break
                    matched_parts.append((p_entry, p_titles))
                if all_ok:
                    emitted = []
                    for p_entry, p_titles in matched_parts:
                        if normalize_vi_key(p_entry.vi) == "chính phủ" and any(
                            normalize_vi_key(t) == "thủ tướng" for t in p_titles
                        ):
                            continue
                        add_hint(
                            {
                                "label": "CO_QUAN",
                                "vi": p_entry.vi,
                                "en": p_entry.en,
                                "raw_span": raw_text,
                                "stripped_titles": titles + p_titles,
                                "from_compound": True,
                            }
                        )
                        emitted.append({"vi": p_entry.vi, "en": p_entry.en})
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
            if domain not in VAN_BAN_ENABLED_DOMAINS:
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "rejected",
                        "reason": "van_ban_disabled_for_domain",
                    }
                )
                continue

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

            codes = DOC_CODE_RE.findall(cleaned)
            if not codes:
                decisions.append(
                    {
                        "label": label,
                        "raw_text": raw_text,
                        "start": start,
                        "end": end,
                        "status": "rejected",
                        "reason": "no_doc_code",
                        "cleaned_text": cleaned,
                    }
                )
                continue

            emitted = []
            for code in codes:
                code_en = normalize_doc_code_en(code)
                add_hint(
                    {
                        "label": "VAN_BAN",
                        "vi": code,
                        "en": code_en,
                        "raw_span": raw_text,
                        "cleaned_text": cleaned,
                        "stripped_titles": [],
                        "from_compound": False,
                    }
                )
                emitted.append({"vi": code, "en": code_en})
            decisions.append(
                {
                    "label": label,
                    "raw_text": raw_text,
                    "start": start,
                    "end": end,
                    "status": "accepted",
                    "reason": "doc_code_extracted",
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
                "reason": "unknown_label",
            }
        )

    return accepted, decisions


def _hint_candidate_patterns(hint: dict) -> list[re.Pattern[str]]:
    """Build case/apostrophe/plural-tolerant regex patterns for a hint target."""
    en_norm = normalize_en_match(hint["en"])
    variants = [en_norm]

    # When source had 'Bộ trưởng Bộ X', 'Minister of X' is equivalent to 'Ministry of X'.
    titles = [normalize_vi_key(t) for t in hint.get("stripped_titles") or []]
    if "bộ trưởng" in titles and en_norm.startswith("ministry of "):
        variants.append("minister of " + en_norm[len("ministry of ") :])

    patterns: list[re.Pattern[str]] = []
    for var in variants:
        if hint["label"] == "VAN_BAN":
            # Accept either ASCII D or Vietnamese Đ in code comparison.
            pat = re.escape(var).replace("d", "[dđ]")
            patterns.append(re.compile(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", re.IGNORECASE))
            continue

        # Allow optional plural 's' on the final word (e.g. Committee -> Committees)
        # and flexible hyphen/space around hyphenated modifiers.
        escaped = re.escape(var)
        escaped = escaped.replace(r"\-", r"[-\s]")
        if re.search(r"[a-z]$", var) and not var.endswith("s"):
            escaped = escaped + r"s?"
        patterns.append(re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE))
    return patterns


def is_hint_satisfied(hint: dict, english_text: str) -> bool:
    norm_en = normalize_en_match(english_text)
    return any(pat.search(norm_en) is not None for pat in _hint_candidate_patterns(hint))


def select_hints_for_retranslation(
    accepted_hints: list[dict], baseline_en: str
) -> tuple[bool, list[dict], list[dict]]:
    """Determine if baseline_en is suspected wrong on any accepted hint.

    Returns `(should_retranslate, unsatisfied_hints, prompt_hints)`.
    Only unsatisfied hints (plus VAN_BAN code anchors in the same segment) are
    placed into the HY_TERMS prompt to avoid nudging already-correct mentions.
    """
    unsatisfied = [h for h in accepted_hints if not is_hint_satisfied(h, baseline_en)]
    if not unsatisfied:
        return False, [], []

    prompt_hints: list[dict] = []
    seen: set[tuple[str, str]] = set()
    # Put unsatisfied CO_QUAN / VAN_BAN hints first, then any VAN_BAN code anchors.
    for h in unsatisfied + [x for x in accepted_hints if x["label"] == "VAN_BAN"]:
        key = (h["vi"], h["en"])
        if key not in seen:
            seen.add(key)
            prompt_hints.append(h)
    return True, unsatisfied, prompt_hints


def build_hy_terms_prompt(source_text: str, prompt_hints: list[dict]) -> tuple[str, str]:
    """Build exact VLSP HY_TERMS user prompt and full chat-templated prompt."""
    if not prompt_hints:
        raise ValueError("prompt_hints must be non-empty for HY_TERMS prompt")
    refs = "\n".join(f"{h['vi']} translates to {h['en']}" for h in prompt_hints)
    user_prompt = HY_TERMS_TEMPLATE.format(refs=refs, src=source_text)
    chat_prompt = f"{HY_BOS}{HY_USER}{user_prompt}{HY_ASSISTANT}"
    return user_prompt, chat_prompt


def compute_max_new_tokens(source_tokens: int, prompt_tokens: int, seq_limit: int = 4096) -> int:
    """Exact VLSP s05_budget formula."""
    headroom = max(64, seq_limit - prompt_tokens - 32)
    budget = max(256, ceil(2.5 * source_tokens) + 128)
    return min(headroom, budget)


def _extract_expected_numbers(source_vi: str) -> tuple[list[str], set[int]]:
    """Extract numeric tokens and identify month integers appearing in Vietnamese dates."""
    month_values: set[int] = set()
    for match in VI_SLASH_DATE_RE.finditer(source_vi):
        month = int(match.group(2))
        if 1 <= month <= 12:
            month_values.add(month)
    for match in VI_WORD_DATE_RE.finditer(source_vi):
        month = int(match.group(2))
        if 1 <= month <= 12:
            month_values.add(month)
    for match in VI_MONTH_ONLY_RE.finditer(source_vi):
        month = int(match.group(1))
        if 1 <= month <= 12:
            month_values.add(month)

    # Exclude numbers inside document codes (checked separately with doc_code check).
    stripped = DOC_CODE_RE.sub(" ", source_vi)
    nums = NUMBER_TOKEN_RE.findall(stripped)
    return nums, month_values


def _number_present_in_en(num_token: str, en_norm: str, month_values: set[int]) -> bool:
    if re.search(rf"(?<!\d){re.escape(num_token)}(?!\d)", en_norm):
        return True
    # Allow stripped leading zeros (e.g. '03' -> '3', '05' -> '5').
    if num_token.isdigit():
        stripped = str(int(num_token))
        if re.search(rf"(?<!\d){re.escape(stripped)}(?!\d)", en_norm):
            return True
        val = int(num_token)
        if val in month_values:
            if any(re.search(rf"\b{m}\b", en_norm) for m in MONTH_NAMES.get(val, ())):
                return True
    return False


def _has_repetition_loop(text: str) -> bool:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 18:
        return False
    for n in (5, 6, 8):
        for i in range(0, len(words) - 3 * n + 1):
            chunk = words[i : i + n]
            if words[i + n : i + 2 * n] == chunk and words[i + 2 * n : i + 3 * n] == chunk:
                return True
    return False


def validate_retranslation(
    *,
    source_vi: str,
    baseline_en: str,
    candidate_en: str,
    accepted_hints: list[dict],
    unsatisfied_hints: list[dict],
    eos: bool = True,
) -> dict:
    """Validate candidate re-translation for target fix + number/code/structure preservation."""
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

    checks["no_repetition_loop"] = not _has_repetition_loop(cand)
    if not checks["no_repetition_loop"]:
        failures.append("repetition_loop_detected")

    # 1. Target entity fix check + no regression on previously satisfied hints.
    fixed_hints = [h for h in unsatisfied_hints if is_hint_satisfied(h, cand)]
    checks["target_entity_fixed"] = bool(fixed_hints)
    if not checks["target_entity_fixed"]:
        failures.append("target_entity_not_fixed")

    previously_ok = [h for h in accepted_hints if is_hint_satisfied(h, base)]
    regressed = [h for h in previously_ok if not is_hint_satisfied(h, cand)]
    checks["no_hint_regression"] = not regressed
    if regressed:
        failures.append(
            "hint_regression:" + ",".join(h["vi"] for h in regressed)
        )

    # 2. Document codes preservation.
    en_norm = normalize_en_match(cand)
    source_codes = DOC_CODE_RE.findall(source_vi)
    missing_codes = []
    for code in source_codes:
        code_en = normalize_doc_code_en(code).lower()
        pat = re.escape(code_en).replace("d", "[dđ]")
        if re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", en_norm) is None:
            missing_codes.append(code)
    checks["doc_codes_preserved"] = not missing_codes
    if missing_codes:
        failures.append("missing_doc_codes:" + ",".join(sorted(set(missing_codes))))

    # 3. Numbers preservation (with Vietnamese date-month awareness, excluding doc codes).
    expected_nums, month_values = _extract_expected_numbers(source_vi)
    en_no_codes = DOC_CODE_RE.sub(" ", en_norm)
    missing_nums = [
        num for num in expected_nums if not _number_present_in_en(num, en_no_codes, month_values)
    ]
    checks["numbers_preserved"] = not missing_nums
    if missing_nums:
        failures.append("missing_numbers:" + ",".join(sorted(set(missing_nums))))

    # 4. Structure preservation: leading list/clause marker + length ratio + Vietnamese residue.
    src_marker = LEADING_LIST_MARKER_RE.match(source_vi)
    marker_ok = True
    if src_marker:
        cand_marker = LEADING_LIST_MARKER_RE.match(cand)
        if cand_marker is None:
            marker_ok = False
        elif src_marker.group(1) is not None and cand_marker.group(1) is None:
            marker_ok = False
        elif src_marker.group(2) is not None:
            # Numeric clause marker (e.g. '1. ' or '3. ')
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
        "length_ratio": round(ratio, 3),
    }


def plan_demo_segments(
    *,
    demo_ids: list[str],
    baseline_by_id: dict[str, dict],
    glossary_index: dict[str, GlossaryEntry],
    t22_meta_by_id: dict[str, dict] | None = None,
) -> list[dict]:
    """Run deterministic filtering, suspected-error detection, and HY_TERMS prompt prep."""
    plans: list[dict] = []
    for idx, seg_id in enumerate(demo_ids, start=1):
        if seg_id not in baseline_by_id:
            raise ValueError(f"Demo segment_id {seg_id!r} missing from baseline file")
        row = baseline_by_id[seg_id]
        accepted_hints, span_decisions = filter_entities_for_hints(
            domain=row["domain"],
            source_text=row["text"],
            pred_b_entities=row.get("pred_b_entities") or [],
            glossary_index=glossary_index,
        )
        should_retranslate, unsatisfied_hints, prompt_hints = select_hints_for_retranslation(
            accepted_hints, row["hy_mt2_en"]
        )
        user_prompt = ""
        chat_prompt = ""
        skip_reason = ""
        if should_retranslate:
            user_prompt, chat_prompt = build_hy_terms_prompt(row["text"], prompt_hints)
        elif not accepted_hints:
            skip_reason = "no_valid_hints_after_filter"
        else:
            skip_reason = "baseline_already_satisfies_all_hints"

        t22_meta = (t22_meta_by_id or {}).get(seg_id, {})
        plans.append(
            {
                "stt": idx,
                "segment_id": seg_id,
                "sample_id": row["sample_id"],
                "domain": row["domain"],
                "t22_group": t22_meta.get("nhom", ""),
                "t22_hy_mt2_nghi_sai": t22_meta.get("hy_mt2_nghi_sai", ""),
                "t22_note": t22_meta.get("ghi_chu", ""),
                "text": row["text"],
                "baseline_en": row["hy_mt2_en"],
                "alignment_type": row.get("alignment_type", ""),
                "alignment_note": row.get("alignment_note", ""),
                "raw_pred_b_count": len(row.get("pred_b_entities") or []),
                "span_decisions": span_decisions,
                "accepted_hints": accepted_hints,
                "unsatisfied_hints": unsatisfied_hints,
                "prompt_hints": prompt_hints,
                "should_retranslate": should_retranslate,
                "skip_reason": skip_reason,
                "user_prompt": user_prompt,
                "chat_prompt": chat_prompt,
            }
        )
    return plans
