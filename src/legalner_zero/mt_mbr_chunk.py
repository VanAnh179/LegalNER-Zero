"""Tier 1 (Entity-Aware Unit-level MBR + upgraded post-check) and Tier 2
(7-kind layout parser + 1,600-token chunked VI->EN translation) MT extensions.

Isolated extension module for personal experiments on branch `ext/mt-mbr-chunk`.
Does not modify locked LegalNER-Zero T20/T24/T25 code or outputs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil
import re
import unicodedata
from typing import Callable

from legalner_zero.hymt2_demo import (
    DOC_CODE_RE,
    HY_ASSISTANT,
    HY_BOS,
    HY_USER,
    LEAKED_MARKER_RE,
    LEADING_LIST_MARKER_RE,
    VI_DIACRITIC_WORD_RE,
    _extract_expected_numbers,
    _has_repetition_loop,
    _number_present_in_en,
    normalize_doc_code_en,
    normalize_en_match,
    normalize_vi_key,
)

# Exact VLSP HY A1 plain translation prompt (from VLSP s04_prompt.py).
HY_DEFAULT_TEMPLATE = (
    "Translate the following text into English. Note that you should only output the "
    "translated result without any additional explanation:\n\n{src}"
)

# Institutional head nouns allowed to inflect singular <-> plural inside CO_QUAN hints.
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

_STOPWORDS_EN = frozenset({"the", "of", "and", "or", "in", "on", "to", "for", "a", "an", "by", "at", "with"})

# ---------------------------------------------------------------------------
# Pure-Python sentence-level chrF (Popovic 2015) and Unit-level MBR
# ---------------------------------------------------------------------------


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
    """Compute mean pairwise chrF utility (Eq. 1) for each candidate in the pool."""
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
# Tier 1A: Upgraded post-check & mid-phrase plural/article entity matching
# ---------------------------------------------------------------------------


def _build_flexible_agency_regex(phrase: str) -> re.Pattern[str]:
    """Build regex allowing optional 'the' and mid-phrase singular/plural on head nouns."""
    tokens = [
        t for t in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", phrase.lower())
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


def _hint_candidate_patterns_v2(hint: dict) -> list[re.Pattern[str]]:
    en_norm = normalize_en_match(hint["en"])
    variants = [en_norm]
    titles = [normalize_vi_key(t) for t in hint.get("stripped_titles") or []]
    if "bộ trưởng" in titles and en_norm.startswith("ministry of "):
        variants.append("minister of " + en_norm[len("ministry of ") :])

    patterns: list[re.Pattern[str]] = []
    for var in variants:
        if hint["label"] == "VAN_BAN":
            pat = re.escape(var).replace("d", "[dđ]")
            patterns.append(re.compile(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", re.IGNORECASE))
        else:
            patterns.append(_build_flexible_agency_regex(var))
    return patterns


def is_hint_satisfied_v2(hint: dict, english_text: str) -> bool:
    norm_en = normalize_en_match(english_text)
    return any(pat.search(norm_en) is not None for pat in _hint_candidate_patterns_v2(hint))


def has_short_repetition_loop(text: str) -> bool:
    """Detect degenerate consecutive repetitions (2-4 word loops in ALL-CAPS/titles + 5-8 word loops).

    Specifically catches signature/header hallucination loops like
    'PP. THE GENERAL DEPUTY GENERAL DEPUTY GENERAL' while avoiding false positives
    on legitimate repeated legal phrases.
    """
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
) -> dict:
    """Upgraded Tier 1A preservation gate with short-repetition guard and flexible agency matching."""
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

    fixed_hints = [h for h in unsatisfied_hints if is_hint_satisfied_v2(h, cand)]
    checks["target_entity_fixed"] = bool(fixed_hints)
    if not checks["target_entity_fixed"]:
        failures.append("target_entity_not_fixed")

    previously_ok = [h for h in accepted_hints if is_hint_satisfied_v2(h, base)]
    regressed = [h for h in previously_ok if not is_hint_satisfied_v2(h, cand)]
    checks["no_hint_regression"] = not regressed
    if regressed:
        failures.append("hint_regression:" + ",".join(h["vi"] for h in regressed))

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

    expected_nums, month_values = _extract_expected_numbers(source_vi)
    en_no_codes = DOC_CODE_RE.sub(" ", en_norm)
    missing_nums = [
        num for num in expected_nums if not _number_present_in_en(num, en_no_codes, month_values)
    ]
    checks["numbers_preserved"] = not missing_nums
    if missing_nums:
        failures.append("missing_numbers:" + ",".join(sorted(set(missing_nums))))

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
# Tier 1B: Entity-Aware Unit-level MBR selector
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
) -> dict:
    """Select the best re-translation from a candidate pool via Entity-Aware Unit-level MBR.

    Each entry in `candidates` must have keys `text`, `eos`, and optionally `mode`, `seed`.
    Candidate 0 is conventionally the greedy HY_TERMS output (tie-breaking favors earliest).
    """
    if not candidates:
        return {
            "decision": "rejected_fallback",
            "final_en": baseline_en,
            "selected_index": -1,
            "selected_mode": "baseline",
            "valid_count": 0,
            "candidates": [],
        }

    texts = [str(c.get("text") or "").strip() for c in candidates]
    mbr_scores = compute_mbr_chrf(texts)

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
        )
        base_chrf = sentence_chrf(txt, baseline_en) if baseline_en.strip() else 0.0
        fix_ratio = float(val["fixed_ratio"])
        utility = mbr_scores[idx] + lambda_fix * fix_ratio + lambda_base * base_chrf

        entry = {
            "index": idx,
            "mode": str(cand.get("mode") or f"cand_{idx}"),
            "seed": cand.get("seed"),
            "text": txt,
            "eos": bool(cand.get("eos", True)),
            "mbr_chrf": round(mbr_scores[idx], 3),
            "chrf_to_baseline": round(base_chrf, 3),
            "fixed_ratio": round(fix_ratio, 3),
            "utility": round(utility, 3),
            "accepted": val["accepted"],
            "failures": val["failures"],
            "fixed_hints": val["fixed_hints"],
        }
        scored.append(entry)

        # Strict '>' gives ties to the earliest candidate (greedy first, paper Section 4.4).
        if val["accepted"] and utility > best_utility:
            best_utility = utility
            best_idx = idx

    valid_count = sum(1 for s in scored if s["accepted"])
    if best_idx >= 0:
        return {
            "decision": "accepted_mbr",
            "final_en": texts[best_idx],
            "selected_index": best_idx,
            "selected_mode": scored[best_idx]["mode"],
            "selected_utility": scored[best_idx]["utility"],
            "selected_mbr_chrf": scored[best_idx]["mbr_chrf"],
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
        "valid_count": 0,
        "candidates": scored,
    }


# ---------------------------------------------------------------------------
# Tier 2: 7-Kind Layout Parser + 1,600-token VI->EN Chunked Translation
# ---------------------------------------------------------------------------

_SEPARATOR_LINE_RE = re.compile(
    r"^\s*(?:\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?|[-_=*.·]{4,})\s*$"
)
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:[-–—]\s*)?(?:Trang\s+|Page\s+)?\d{1,4}(?:\s*[-–—])?\s*$", re.I)
_HEADER_ROW_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?(?:"
    r"CỘNG\s+HÒA\s+XÃ\s+HỘI\s+CHỦ\s+NGHĨA\s+VIỆT\s+NAM|"
    r"Độc\s+lập\s*[-–—]\s*Tự\s+do\s*[-–—]\s*Hạnh\s+phúc|"
    r"Số\s*:\s*\S+|"
    r"(?:Hà\s+Nội|TP\.?\s*Hồ\s+Chí\s+Minh|[A-ZÀ-Ỹ][^\n,]{1,30}),\s*ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}"
    r")",
    re.I,
)
_HEADING_V2_RE = re.compile(
    r"^\s*(?:#{1,6}\s+|(?:\*\*|__)?(?:"
    r"(?:Phần|Chương|Mục|Tiểu\s+mục|Điều|PHỤ\s+LỤC|KẾ\s+HOẠCH|QUY\s+CHẾ|QUY\s+ĐỊNH|"
    r"QUYẾT\s+ĐỊNH|NGHỊ\s+ĐỊNH|THÔNG\s+TƯ|CÔNG\s+ĐIỆN|LUẬT|BỘ\s+LUẬT|CHỈ\s+THỊ|"
    r"Part|Chapter|Section|Article|Appendix|Annex)\b|"
    r"[IVXLCDM]+\.\s+\S|"
    r"\(Kèm\s+theo\b|"
    r"Đơn\s+vị\s+tính\s*:"
    r"))",
    re.I,
)
_SIGNATURE_ROLE_RE = re.compile(
    r"^\s*(?:\*\*|__)?(?:"
    r"KT\.|TM\.|TL\.|TUQ\.|"
    r"Nơi\s+nhận\s*:|"
    r"(?:PHÓ\s+)?(?:THỦ\s+TƯỚNG|BỘ\s+TRƯỞNG|THỨ\s+TRƯỞNG|CHỦ\s+TỊCH|TỔNG\s+CỤC\s+TRƯỞNG|"
    r"CỤC\s+TRƯỞNG|GIÁM\s+ĐỐC|CHÁNH\s+ÁN|VIỆN\s+TRƯỞNG|TỔNG\s+KIỂM\s+TOÁN)\b|"
    r"\(?đã\s+ký\)?|\(?signed\)?"
    r")",
    re.I,
)
_LIST_START_RE = re.compile(r"^\s*(?:[-*+•]\s+|\d+[.)]\s+|[a-zđ][.)]\s+)", re.I)
_MULTI_SPACE_COLS_RE = re.compile(r"\S\s{3,}\S")
_TABLE_ROW_NUM_START_RE = re.compile(r"^\s*\d{1,3}\s{2,}\S")
_LETTER_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9À-ỹĐđ]")


@dataclass(frozen=True)
class LayoutBlock:
    """One layout block produced by `parse_layout_v2` (lossless on raw layout)."""

    block_id: int
    kind: str  # header_row | heading | paragraph | table_row | signature_row | separator | page_number
    text: str  # cleaned single-line unit text for translation (or raw for non-translatable)
    raw: str  # exact original slice(s) from source document
    translatable: bool
    leading_ws: str = ""
    trailing_nl: str = "\n"
    is_pipe_table: bool = False
    pipe_cells: tuple[tuple[str, bool], ...] = ()  # (cell_text, translatable)


def _is_all_caps_title_line(stripped: str) -> bool:
    letters = re.findall(r"[A-Za-zÀ-ỹĐđ]", stripped)
    if len(letters) < 4 or len(stripped) > 120:
        return False
    upper = sum(1 for c in letters if c.isupper())
    return (upper / len(letters)) >= 0.85


def _is_person_name_line(stripped: str) -> bool:
    words = stripped.strip("*_ ").split()
    if not (2 <= len(words) <= 5):
        return False
    if _is_all_caps_title_line(stripped):
        return False
    return all(w[:1].isupper() and any(ch.islower() for ch in w[1:]) for w in words)


def _split_pipe_row(line_no_nl: str) -> list[tuple[str, bool]] | None:
    if "|" not in line_no_nl or "\\|" in line_no_nl:
        return None
    parts = line_no_nl.split("|")
    if len(parts) < 3:
        return None
    out: list[tuple[str, bool]] = []
    for p in parts:
        cleaned = re.sub(r"\s+", " ", p).strip()
        out.append((p, bool(_LETTER_OR_DIGIT_RE.search(cleaned))))
    return out


def parse_layout_v2(text: str) -> list[LayoutBlock]:
    """Parse Vietnamese legal Markdown into 7 layout kinds following VLSP winner Section 4.1.

    Key upgrades over legacy `structure.py`:
    - Separates `signature_row` (including role lines + signer name) from subsequent
      appendix titles and space-aligned tables (fixes `Bat_dong_san/73:SEG_000028`).
    - Recognizes both Markdown pipe tables and space-aligned multi-column table blocks.
    - Joins hard-wrapped body lines into paragraphs and adjacent ALL-CAPS header/title lines
      into single coherent units while preserving exact whitespace/separator structure.
    """
    lines = text.splitlines(keepends=True)
    blocks: list[LayoutBlock] = []
    in_signature = False
    in_space_table = False

    def add_block(
        kind: str,
        unit_text: str,
        raw: str,
        translatable: bool,
        leading_ws: str = "",
        trailing_nl: str = "\n",
        is_pipe_table: bool = False,
        pipe_cells: tuple[tuple[str, bool], ...] = (),
    ) -> None:
        blocks.append(
            LayoutBlock(
                block_id=len(blocks),
                kind=kind,
                text=unit_text,
                raw=raw,
                translatable=translatable and bool(_LETTER_OR_DIGIT_RE.search(unit_text)),
                leading_ws=leading_ws,
                trailing_nl=trailing_nl,
                is_pipe_table=is_pipe_table,
                pipe_cells=pipe_cells,
            )
        )

    pending_kind: str | None = None
    pending_lines: list[str] = []

    def flush_pending() -> None:
        nonlocal pending_kind, pending_lines
        if not pending_lines or pending_kind is None:
            pending_kind = None
            pending_lines = []
            return
        raw = "".join(pending_lines)
        first = pending_lines[0]
        leading_ws = first[: len(first) - len(first.lstrip(" \t"))]
        trailing_nl = "\n" if raw.endswith("\n") else ""
        joined = re.sub(r"\s+", " ", raw).strip()
        add_block(pending_kind, joined, raw, True, leading_ws=leading_ws, trailing_nl=trailing_nl)
        pending_kind = None
        pending_lines = []

    i = 0
    while i < len(lines):
        line = lines[i]
        no_nl = line.rstrip("\r\n")
        trailing_nl = line[len(no_nl) :]
        stripped = no_nl.strip()
        leading_ws = no_nl[: len(no_nl) - len(no_nl.lstrip(" \t"))]

        # 1. Blank or decorative separator lines.
        if not stripped or _SEPARATOR_LINE_RE.match(no_nl):
            flush_pending()
            in_signature = False
            in_space_table = False
            add_block("separator", no_nl, line, False, leading_ws="", trailing_nl=trailing_nl)
            i += 1
            continue

        # 2. Standalone page number.
        if _PAGE_NUMBER_RE.match(no_nl):
            flush_pending()
            add_block("page_number", stripped, line, False, leading_ws=leading_ws, trailing_nl=trailing_nl)
            i += 1
            continue

        # 3. Markdown pipe table row.
        pipe_cells = _split_pipe_row(no_nl)
        if pipe_cells is not None:
            flush_pending()
            in_signature = False
            in_space_table = False
            add_block(
                "table_row",
                stripped,
                line,
                any(tr for _, tr in pipe_cells),
                leading_ws=leading_ws,
                trailing_nl=trailing_nl,
                is_pipe_table=True,
                pipe_cells=tuple(pipe_cells),
            )
            i += 1
            continue

        # 4. Header rows (national motto, doc number, date line).
        if _HEADER_ROW_RE.match(no_nl):
            flush_pending()
            in_signature = False
            in_space_table = False
            add_block("header_row", stripped, line, True, leading_ws=leading_ws, trailing_nl=trailing_nl)
            i += 1
            continue

        # 5. Signature block lines (role lines, Nơi nhận, and signer name right after role).
        if _SIGNATURE_ROLE_RE.match(no_nl):
            flush_pending()
            in_signature = True
            in_space_table = False
            add_block("signature_row", stripped, line, True, leading_ws=leading_ws, trailing_nl=trailing_nl)
            i += 1
            continue

        if in_signature and _is_person_name_line(stripped):
            flush_pending()
            # Signer proper name: keep untranslated / separate so it never glues to an appendix below.
            add_block("signature_row", stripped, line, False, leading_ws=leading_ws, trailing_nl=trailing_nl)
            in_signature = False
            i += 1
            continue

        # 6. Structural headings / attachment notes / unit lines.
        if _HEADING_V2_RE.match(no_nl):
            flush_pending()
            in_signature = False
            in_space_table = False
            add_block("heading", stripped, line, True, leading_ws=leading_ws, trailing_nl=trailing_nl)
            i += 1
            continue

        # 7. Space-aligned multi-column table rows (e.g. Bat_dong_san/73 end-of-doc form).
        is_multi_col = bool(_MULTI_SPACE_COLS_RE.search(stripped))
        if is_multi_col or (in_space_table and (_TABLE_ROW_NUM_START_RE.match(no_nl) or len(stripped) <= 45)):
            flush_pending()
            in_signature = False
            in_space_table = True
            add_block(
                "table_row",
                re.sub(r"\s+", " ", stripped),
                line,
                True,
                leading_ws=leading_ws,
                trailing_nl=trailing_nl,
            )
            i += 1
            continue

        in_space_table = False
        in_signature = False

        # 8. Adjacent ALL-CAPS centered/title lines: join into one heading unit (paper Section 4.1).
        if _is_all_caps_title_line(stripped):
            if pending_kind != "heading":
                flush_pending()
                pending_kind = "heading"
            pending_lines.append(line)
            i += 1
            continue

        # 9. List items start a fresh paragraph unit; continuation lines join into current paragraph.
        if _LIST_START_RE.match(no_nl):
            flush_pending()
            pending_kind = "paragraph"
            pending_lines.append(line)
            i += 1
            continue

        if pending_kind != "paragraph":
            flush_pending()
            pending_kind = "paragraph"
        pending_lines.append(line)
        i += 1

    flush_pending()
    return blocks


@dataclass(frozen=True)
class TranslationUnit:
    unit_id: int
    block_id: int
    cell_index: int | None  # None for non-pipe blocks; cell index for pipe table rows
    kind: str
    text: str


def extract_translation_units(blocks: list[LayoutBlock]) -> list[TranslationUnit]:
    """Flatten translatable blocks and pipe-table cells into an ordered list of units."""
    units: list[TranslationUnit] = []
    for blk in blocks:
        if not blk.translatable:
            continue
        if blk.is_pipe_table:
            for ci, (cell_raw, cell_tr) in enumerate(blk.pipe_cells):
                if not cell_tr:
                    continue
                clean = re.sub(r"\s+", " ", cell_raw).strip()
                if clean:
                    units.append(
                        TranslationUnit(
                            unit_id=len(units),
                            block_id=blk.block_id,
                            cell_index=ci,
                            kind="table_row",
                            text=clean,
                        )
                    )
        else:
            units.append(
                TranslationUnit(
                    unit_id=len(units),
                    block_id=blk.block_id,
                    cell_index=None,
                    kind=blk.kind,
                    text=blk.text,
                )
            )
    return units


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~3.2 Vietnamese chars per token) when tokenizer is absent."""
    return max(1, ceil(len(text) / 3.2))


def split_overlong_unit(text: str, budget_tokens: int, token_len_fn: Callable[[str], int]) -> list[str]:
    """Split a single unit exceeding chunk budget at sentence/clause/word boundaries."""
    if token_len_fn(text) <= budget_tokens:
        return [text]

    for sep_pat in (r"(?<=[.!?;])\s+", r"(?<=[,:])\s+", r"\s+"):
        parts = [p.strip() for p in re.split(sep_pat, text) if p.strip()]
        if len(parts) <= 1:
            continue
        grouped: list[str] = []
        buf: list[str] = []
        for p in parts:
            candidate = " ".join(buf + [p])
            if buf and token_len_fn(candidate) > budget_tokens:
                grouped.append(" ".join(buf))
                buf = [p]
            else:
                buf.append(p)
        if buf:
            grouped.append(" ".join(buf))
        if all(token_len_fn(g) <= budget_tokens for g in grouped):
            return grouped
    return [text]


def pack_chunks(
    units: list[TranslationUnit],
    *,
    budget_tokens: int = 1600,
    token_len_fn: Callable[[str], int] | None = None,
) -> list[list[TranslationUnit]]:
    """Pack translation units into ordered chunks under `budget_tokens` (VLSP winner Section 4.1).

    Starts a new chunk before a `heading` once the current chunk is at least half full,
    so chunks naturally follow parts, chapters, and articles.
    """
    tlen = token_len_fn or estimate_tokens
    chunks: list[list[TranslationUnit]] = []
    cur: list[TranslationUnit] = []
    cur_tokens = 0
    half_budget = budget_tokens // 2

    for u in units:
        u_tokens = tlen(u.text) + 1  # +1 for newline separator
        if cur:
            should_break_heading = u.kind == "heading" and cur_tokens >= half_budget
            would_overflow = (cur_tokens + u_tokens) > budget_tokens
            if should_break_heading or would_overflow:
                chunks.append(cur)
                cur = []
                cur_tokens = 0
        cur.append(u)
        cur_tokens += u_tokens

    if cur:
        chunks.append(cur)
    return chunks


def build_hy_default_prompt(source_text: str) -> tuple[str, str]:
    user_prompt = HY_DEFAULT_TEMPLATE.format(src=source_text)
    chat_prompt = f"{HY_BOS}{HY_USER}{user_prompt}{HY_ASSISTANT}"
    return user_prompt, chat_prompt


def rebuild_document(
    blocks: list[LayoutBlock],
    units: list[TranslationUnit],
    translated_by_unit_id: dict[int, str],
) -> str:
    """Reconstruct target Markdown document preserving original layout structure."""
    block_trans: dict[int, str] = {}
    pipe_trans: dict[tuple[int, int], str] = {}

    for u in units:
        if u.unit_id not in translated_by_unit_id:
            raise ValueError(f"Missing translation for unit_id={u.unit_id}")
        tr = translated_by_unit_id[u.unit_id]
        if u.cell_index is None:
            block_trans[u.block_id] = tr
        else:
            pipe_trans[(u.block_id, u.cell_index)] = tr

    out_parts: list[str] = []
    for blk in blocks:
        if not blk.translatable:
            out_parts.append(blk.raw)
            continue
        if blk.is_pipe_table:
            rendered_cells: list[str] = []
            for ci, (cell_raw, cell_tr) in enumerate(blk.pipe_cells):
                if cell_tr and (blk.block_id, ci) in pipe_trans:
                    lead = " " if cell_raw.startswith(" ") else ""
                    trail = " " if cell_raw.endswith(" ") else ""
                    rendered_cells.append(f"{lead}{pipe_trans[(blk.block_id, ci)].strip()}{trail}")
                else:
                    rendered_cells.append(cell_raw)
            out_parts.append("|".join(rendered_cells) + blk.trailing_nl)
        else:
            out_parts.append(blk.leading_ws + block_trans[blk.block_id].strip() + blk.trailing_nl)
    return "".join(out_parts)
