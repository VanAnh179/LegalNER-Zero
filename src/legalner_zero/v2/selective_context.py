"""Selective Context Gating and context ablation builders for LegalNER-Zero v2."""

from __future__ import annotations

import re

CONTEXT_MODES = (
    "no_context",
    "heading_only",
    "neighbors_only",
    "full_b",
    "selective_gating",
)

ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")
ACRONYM_RE = re.compile(r"\b[A-ZĐ]{2,6}\b")
ANAPHORIC_OR_BARE_RE = re.compile(
    r"\b(?:bộ\s+này|luật\s+này|nghị\s+định\s+này|thông\s+tư\s+này|"
    r"đơn\s+vị\s+(?:phối\s+hợp|chủ\s+trì|liên\s+quan)|"
    r"(?:của|theo|tại)\s+(?:bộ|cục|vụ|viện|trung\s+tâm)(?=\s*[,.;:]|\s|$))\b",
    re.IGNORECASE,
)


def build_context_input(
    text: str,
    heading: str = "",
    before: str = "",
    after: str = "",
    mode: str = "full_b",
) -> tuple[str, int]:
    """Construct the model input window and character offset of `text` for a given context mode."""
    if mode not in CONTEXT_MODES:
        raise ValueError(f"Unsupported context mode {mode!r}; expected one of {CONTEXT_MODES}")

    if mode == "no_context":
        return text, 0

    clean_heading = heading.strip() if mode in ("heading_only", "full_b", "selective_gating") else ""
    clean_before = before.strip() if mode in ("neighbors_only", "full_b", "selective_gating") else ""
    clean_after = after.strip() if mode in ("neighbors_only", "full_b", "selective_gating") else ""

    prefix = "\n\n".join(part for part in (clean_heading, clean_before) if part)
    if prefix:
        prefix += "\n\n"
    suffix = f"\n\n{clean_after}" if clean_after else ""
    return prefix + text + suffix, len(prefix)


def needs_context_trigger(
    text: str,
    base_predictions: list[dict] | None = None,
    low: float = 0.30,
    high: float = 0.70,
) -> tuple[bool, list[str]]:
    """Decide whether a segment needs structural context based on uncertainty or anaphora/acronyms."""
    reasons: list[str] = []

    if base_predictions:
        for pred in base_predictions:
            score = pred.get("score")
            if isinstance(score, (int, float)) and low <= float(score) <= high:
                reasons.append("uncertain_span")
                break

    for match in ACRONYM_RE.finditer(text):
        token = match.group(0)
        if not ROMAN_NUMERAL_RE.fullmatch(token):
            reasons.append("legal_acronym")
            break

    if ANAPHORIC_OR_BARE_RE.search(text):
        reasons.append("bare_or_anaphoric_mention")

    return bool(reasons), reasons


def _overlaps(a: dict, b: dict) -> bool:
    return min(a["end"], b["end"]) > max(a["start"], b["start"])


def merge_selective_predictions(
    base_preds: list[dict],
    ctx_preds: list[dict],
    *,
    high_conf_keep: float = 0.75,
    low_conf_drop: float = 0.35,
) -> list[dict]:
    """Merge no-context and context predictions while preventing attention hijacking.

    Keeps all valid `ctx_preds` inside the target segment, retains high-confidence
    `base_preds` (`score >= high_conf_keep`) that were dropped due to context attention
    hijacking without overlapping any `ctx_preds`, and drops low-confidence spurious spans.
    """
    merged: list[dict] = []
    for pred in ctx_preds:
        score = pred.get("score", 1.0)
        if isinstance(score, (int, float)) and float(score) < low_conf_drop:
            continue
        merged.append(dict(pred))

    for base in base_preds:
        score = base.get("score", 0.0)
        if not isinstance(score, (int, float)) or float(score) < high_conf_keep:
            continue
        if any(_overlaps(base, kept) for kept in merged):
            continue
        retained = dict(base)
        retained.setdefault("source", "selective_base_keep")
        merged.append(retained)

    merged.sort(key=lambda item: (item["start"], item["end"], item["label"]))
    return merged
