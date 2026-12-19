"""Stage 3 entity-aware MT (EA-MT) evaluation: M-ETA, EPR, DECR, COMET and COMET-QE.

One input record per segment (VI source -> EN system output):

    {"segment_id": "Bat_dong_san/73:SEG_000028", "doc_id": "Bat_dong_san/73",      # doc_id optional
     "src": "...", "hyp": "...", "ref": "...",                                        # ref optional
     "entities": [{"start": 0, "end": 12, "label": "CO_QUAN", "en_refs": ["..."]}]}  # en_refs optional

`text` is accepted for `src` and `procedure_id` for `doc_id`, so pap_ner_mt_200.jsonl can be read as it is. Without
doc_id the document is the part of segment_id before ":".

Metrics (all over source entity occurrences unless stated):

- M-ETA (SemEval-2025 Task 2, Conia et al. 2025): share of entities whose reference translations `en_refs` contain
  at least one string found in the output. Only entities that carry en_refs are evaluated. The official EA-MT score
  is the harmonic mean of M-ETA and COMET (`ea_mt_score`).
- EPR, entity preservation rate (reference-free, defined for this project, confirmed by the team 16/12): an entity
  with a document number is preserved when every number appears in the output (Đ/D, case and spaces ignored); any
  other entity is preserved when one of its term-memory translations appears. Entities with neither are not checkable
  (see coverage). The primary score is EPR on document numbers (`epr_code`), which needs no glossary; EPR on names
  (`epr_name`) is secondary. With only a glossary, a correct translation spelled differently counts as lost and a
  system given the same glossary as hints is favoured. With a `locator` (locate-and-verify, T50 v2), the glossary is
  only a shortcut: when no glossary translation appears, the locator finds the phrase of the output that renders the
  entity and verifies it (level, place, number, document type, body type, title leak; en_span_finder.verify_pair).
  The name is preserved when a verified phrase is found, whatever its spelling; every name becomes checkable. A body
  named through its head's title ("Bộ trưởng Bộ Tư pháp" -> "Minister of Justice") also counts as preserved.
- DECR, document entity consistency rate (reference-free, defined for this project): for each document, every
  source entity seen at least twice forms a group; the group is consistent when all its occurrences are rendered
  by the same candidate (number, term-memory translation or en_ref; the longest match wins). `strict` counts an
  occurrence with no candidate found as inconsistent; `resolved` keeps only groups where every occurrence was found.
  `strict` is the primary score. DECR is descriptive only (few groups per test set) and says nothing about whether
  the shared rendering is correct; read it together with EPR.
- COMET (needs ref) and COMET-QE (reference-free): system mean of segment scores from an injected scorer, so tests
  and offline runs need no model. CometScorer loads Unbabel models through the `unbabel-comet` package.

Matching is case-insensitive on whole words after Unicode and whitespace normalization.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from statistics import fmean
from typing import Callable, Iterable, Mapping, Sequence
import unicodedata

from legalner_zero.v2.guideline_verifier import DOC_CODE_RE, _normalize_doc_code, _normalize_text

SegmentScorer = Callable[[list[dict]], list[float]]
# (vi entity, label, system output) -> {"status": "found" | ..., "en": phrase}; "found" means located and verified.
Locator = Callable[[list[tuple[str, str, str]]], list[Mapping]]

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize_en(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).translate(_QUOTES)).strip().casefold()


def contains_term(hyp_norm: str, term: str) -> bool:
    term_norm = normalize_en(term)
    if not term_norm:
        return False
    return re.search(rf"(?<![^\W_]){re.escape(term_norm)}(?![^\W_])", hyp_norm) is not None


def normalize_code(text: str) -> str:
    """Upper case, Đ -> D, no spaces around / and - (a code may wrap across lines in the source)."""
    return re.sub(r"\s*([/-])\s*", r"\1", re.sub(r"\s+", " ", _normalize_doc_code(text)))


def doc_codes(text: str) -> list[str]:
    return [normalize_code(code) for code in DOC_CODE_RE.findall(text)]


def code_in(hyp_code: str, code: str) -> bool:
    """Whole-code match: 5/2013/ND-CP is not found inside 15/2013/ND-CP."""
    return re.search(rf"(?<![0-9A-Z]){re.escape(code)}(?![0-9A-Z])", hyp_code) is not None


# ---------------------------------------------------------------- inputs


# T57 (iii) acronym rule for EPR (opt-in: TermMemory(acronym_rule=True), eval_eamt.py --acronym-rule).
# 1. A Vietnamese acronym at the head of an entity is expanded before the term-memory lookup, so "UBND cấp tỉnh"
#    is checked like "Ủy ban nhân dân cấp tỉnh" and "TANDTC" like "Tòa án nhân dân tối cao". Leaving a Vietnamese
#    acronym untranslated in English output does not count as preserved.
# 2. An international acronym (VCCI, WIPO, ...) is preserved when the output keeps the acronym or gives the
#    English full name.
VI_ACRONYMS: dict[str, tuple[str, ...]] = {
    "UBND": ("ủy ban nhân dân",), "HĐND": ("hội đồng nhân dân",), "TAND": ("tòa án nhân dân",),
    "TANDTC": ("tòa án nhân dân tối cao",), "VKSND": ("viện kiểm sát nhân dân",),
    "VKSNDTC": ("viện kiểm sát nhân dân tối cao",), "NHNN": ("ngân hàng nhà nước",),
    "BHXH": ("bảo hiểm xã hội",), "MTTQ": ("mặt trận tổ quốc",),
}
INTL_ACRONYMS: dict[str, tuple[str, ...]] = {
    "VCCI": ("VCCI", "Vietnam Chamber of Commerce and Industry"),
    "WIPO": ("WIPO", "World Intellectual Property Organization"),
    "WTO": ("WTO", "World Trade Organization"),
    "ASEAN": ("ASEAN", "Association of Southeast Asian Nations"),
}


def expand_vi_acronym(vi: str) -> list[str]:
    """'UBND cấp tỉnh' -> ['ủy ban nhân dân cấp tỉnh']; [] when the entity does not start with a known acronym."""
    parts = unicodedata.normalize("NFC", vi).strip().split(None, 1)
    if not parts:
        return []
    head = parts[0].strip("(),.;:").upper()
    rest = parts[1] if len(parts) > 1 else ""
    return [f"{full} {rest}".strip() for full in VI_ACRONYMS.get(head, ())]


class TermMemory:
    """VI term -> EN translations, from dynamic_glossary_clean.jsonl (preferred first, then by frequency)."""

    def __init__(self, entries: Mapping[tuple[str, str], list[str]] | None = None, *, acronym_rule: bool = False):
        self._entries = dict(entries or {})
        self.acronym_rule = acronym_rule

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping], *, acronym_rule: bool = False) -> "TermMemory":
        ranked: dict[tuple[str, str], list[tuple]] = defaultdict(list)
        for row in rows:
            if row.get("en_kind", "translation") != "translation":
                continue  # number-only pairs: numbers are checked directly
            key = (_normalize_text(row["vi"]), row["label"])
            ranked[key].append((not row.get("preferred", False), -int(row.get("frequency", 1)), row["en"]))
        entries = {}
        for key, items in ranked.items():
            seen: list[str] = []
            for *_, en in sorted(items):
                if normalize_en(en) not in {normalize_en(s) for s in seen}:
                    seen.append(en)
            entries[key] = seen
        return cls(entries, acronym_rule=acronym_rule)

    def translations(self, vi: str, label: str) -> list[str]:
        out = list(self._entries.get((_normalize_text(vi), label), []))
        if self.acronym_rule:
            extra = [t for alt in expand_vi_acronym(vi) for t in self._entries.get((_normalize_text(alt), label), [])]
            extra += list(INTL_ACRONYMS.get(unicodedata.normalize("NFC", vi).strip().upper(), ()))
            for term in extra:
                if normalize_en(term) not in {normalize_en(t) for t in out}:
                    out.append(term)
        return out

    def __len__(self) -> int:
        return len(self._entries)


def prepare_records(rows: Iterable[Mapping], hyps: Mapping[str, str] | None = None) -> list[dict]:
    """Normalize field names, attach hypotheses from a separate file, and check entity offsets."""
    records: list[dict] = []
    for row in rows:
        seg_id = str(row["segment_id"])
        src = row.get("src", row.get("text"))
        if src is None:
            raise ValueError(f"{seg_id}: no 'src' or 'text'")
        hyp = hyps[seg_id] if hyps is not None and seg_id in hyps else row.get("hyp")
        if hyp is None:
            raise ValueError(f"{seg_id}: no hypothesis")
        entities = []
        for ent in row.get("entities", []):
            text = src[ent["start"] : ent["end"]]
            if "text" in ent and ent["text"] != text:
                raise ValueError(f"{seg_id}: entity text {ent['text']!r} != src[{ent['start']}:{ent['end']}]")
            entities.append({**ent, "text": text, "en_refs": [r for r in ent.get("en_refs", []) if r.strip()]})
        doc_id = row.get("doc_id") or row.get("procedure_id") or seg_id.split(":")[0]
        records.append(
            {"segment_id": seg_id, "doc_id": str(doc_id), "src": src, "hyp": hyp, "ref": row.get("ref"),
             "entities": entities}
        )
    if hyps is not None:
        missing = set(hyps) - {r["segment_id"] for r in records}
        if missing:
            raise ValueError(f"{len(missing)} hypotheses have no source segment, e.g. {sorted(missing)[:3]}")
    return records


# ---------------------------------------------------------------- metrics


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def m_eta(records: Sequence[Mapping]) -> dict:
    total = correct = 0
    by_label: dict[str, Counter] = defaultdict(Counter)
    n_entities = 0
    for rec in records:
        hyp_norm = normalize_en(rec["hyp"])
        for ent in rec["entities"]:
            n_entities += 1
            if not ent["en_refs"]:
                continue
            hit = any(contains_term(hyp_norm, ref) for ref in ent["en_refs"])
            total += 1
            correct += hit
            by_label[ent["label"]]["evaluated"] += 1
            by_label[ent["label"]]["correct"] += hit
    return {
        "score": _ratio(correct, total),
        "correct": correct,
        "evaluated": total,
        "coverage": _ratio(total, n_entities),
        "by_label": {k: {**v, "score": _ratio(v["correct"], v["evaluated"])} for k, v in sorted(by_label.items())},
    }


def _candidates(ent: Mapping, memory: TermMemory | None) -> tuple[str, list[str]]:
    """('code', numbers) for an entity with a document number, else ('glossary', translations + en_refs)."""
    codes = doc_codes(ent["text"])
    if codes:
        return "code", codes
    terms = (memory.translations(ent["text"], ent["label"]) if memory else []) + list(ent.get("en_refs", []))
    return "glossary", terms


def locate_names(records: Sequence[Mapping], memory: TermMemory | None, locator: Locator) -> None:
    """Ask the locator about every name entity the glossary does not settle; store the answer in ent["_located"]."""
    asks: list[tuple[str, str, str]] = []
    targets: list[dict] = []
    for rec in records:
        hyp_norm = normalize_en(rec["hyp"])
        for ent in rec["entities"]:
            source, cands = _candidates(ent, memory)
            if source == "code" or any(contains_term(hyp_norm, t) for t in cands):
                continue
            asks.append((ent["text"], ent["label"], rec["hyp"]))
            targets.append(ent)
    results = list(locator(asks)) if asks else []
    if len(results) != len(asks):
        raise ValueError(f"locator returned {len(results)} results for {len(asks)} entities")
    from legalner_zero.v2.en_span_finder import fused_title_body

    for ent, result in zip(targets, results):
        status, reasons = result.get("status"), list(result.get("reasons", []))
        # "Bộ trưởng Bộ Tư pháp" -> "Minister of Justice": rejected for a glossary, but the body is kept.
        if (status == "rejected" and ent["label"] == "CO_QUAN" and set(reasons) <= {"title_leak", "body_type_mismatch"}
                and fused_title_body(ent["text"], result.get("en", ""))):
            status = "found_fused_title"
        ent["_located"] = {"status": status, "en": result.get("en", ""), "reasons": reasons}


def entity_preserved(ent: Mapping, hyp: str, memory: TermMemory | None) -> tuple[str, bool | None]:
    """(source, preserved). source: code | glossary | located | unchecked."""
    source, cands = _candidates(ent, memory)
    if source == "code":
        hyp_code = normalize_code(hyp)
        return source, all(code_in(hyp_code, code) for code in cands)
    hyp_norm = normalize_en(hyp)
    if any(contains_term(hyp_norm, term) for term in cands):
        return "glossary", True
    if "_located" in ent:
        return "located", ent["_located"]["status"] in ("found", "found_fused_title")
    if cands:
        return "glossary", False
    return "unchecked", None


def epr(records: Sequence[Mapping], memory: TermMemory | None) -> dict:
    counts: dict[str, Counter] = defaultdict(Counter)
    for rec in records:
        for ent in rec["entities"]:
            source, kept = entity_preserved(ent, rec["hyp"], memory)
            kind = "kind:code" if source == "code" else "kind:name"
            for key in ("all", f"source:{source}", f"label:{ent['label']}", kind):
                counts[key]["entities"] += 1
                if kept is not None:
                    counts[key]["checkable"] += 1
                    counts[key]["preserved"] += kept
    out = {}
    for key, c in sorted(counts.items()):
        out[key] = {
            "score": _ratio(c["preserved"], c["checkable"]),
            "preserved": c["preserved"],
            "checkable": c["checkable"],
            "entities": c["entities"],
            "coverage": _ratio(c["checkable"], c["entities"]),
        }
    return out


def realized_candidate(ent: Mapping, hyp: str, memory: TermMemory | None) -> tuple[bool, str | None]:
    """(has candidates, the candidate found in the output or None)."""
    source, cands = _candidates(ent, memory)
    if not cands:
        return False, None
    if source == "code":
        hyp_code = normalize_code(hyp)
        found = [c for c in cands if code_in(hyp_code, c)]
        return True, "|".join(found) if len(found) == len(cands) else None
    hyp_norm = normalize_en(hyp)
    found = [normalize_en(t) for t in cands if contains_term(hyp_norm, t)]
    if found:
        return True, max(found, key=len)
    located = ent.get("_located")
    if located is not None:
        return True, normalize_en(located["en"]) if located["status"] in ("found", "found_fused_title") else None
    return bool(cands), None


def decr(records: Sequence[Mapping], memory: TermMemory | None) -> dict:
    groups: dict[tuple[str, str, str], list[tuple[bool, str | None]]] = defaultdict(list)
    for rec in records:
        for ent in rec["entities"]:
            key = (rec["doc_id"], _normalize_text(ent["text"]), ent["label"])
            groups[key].append(realized_candidate(ent, rec["hyp"], memory))
    repeated = {k: v for k, v in groups.items() if len(v) >= 2}
    evaluable = {k: v for k, v in repeated.items() if all(has for has, _ in v)}
    strict_ok = sum(1 for v in evaluable.values() if None not in {r for _, r in v} and len({r for _, r in v}) == 1)
    resolved = {k: v for k, v in evaluable.items() if all(r is not None for _, r in v)}
    resolved_ok = sum(1 for v in resolved.values() if len({r for _, r in v}) == 1)
    inconsistent = [
        {"doc_id": k[0], "vi": k[1], "label": k[2], "renderings": [r for _, r in v]}
        for k, v in sorted(evaluable.items())
        if not (None not in {r for _, r in v} and len({r for _, r in v}) == 1)
    ]
    return {
        "strict": _ratio(strict_ok, len(evaluable)),
        "resolved": _ratio(resolved_ok, len(resolved)),
        "groups_repeated": len(repeated),
        "groups_evaluable": len(evaluable),
        "groups_resolved": len(resolved),
        "groups_consistent": strict_ok,
        "documents": len({k[0] for k in evaluable}),
        "inconsistent_examples": inconsistent[:20],
    }


def comet_system(records: Sequence[Mapping], scorer: SegmentScorer, *, reference_free: bool) -> dict:
    items = [
        {"src": r["src"], "mt": r["hyp"], **({} if reference_free else {"ref": r["ref"]})}
        for r in records
        if reference_free or r.get("ref")
    ]
    if not items:
        return {"score": None, "segments": 0, "segment_scores": []}
    scores = [float(s) for s in scorer(items)]
    if len(scores) != len(items):
        raise ValueError(f"scorer returned {len(scores)} scores for {len(items)} segments")
    return {"score": fmean(scores), "segments": len(items), "segment_scores": scores}


def harmonic_mean(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return 0.0 if a + b <= 0 else 2 * a * b / (a + b)


def evaluate(
    records: Sequence[Mapping],
    memory: TermMemory | None = None,
    *,
    comet_scorer: SegmentScorer | None = None,
    comet_qe_scorer: SegmentScorer | None = None,
    locator: Locator | None = None,
) -> dict:
    if locator is not None:
        records = [{**r, "entities": [dict(e) for e in r["entities"]]} for r in records]
        locate_names(records, memory, locator)
    report: dict = {
        "segments": len(records),
        "documents": len({r["doc_id"] for r in records}),
        "entities": sum(len(r["entities"]) for r in records),
        "entities_by_label": dict(Counter(e["label"] for r in records for e in r["entities"])),
        "segments_with_ref": sum(1 for r in records if r.get("ref")),
        "term_memory_entries": len(memory) if memory else 0,
        "name_check": "glossary+locate" if locator is not None else "glossary",
        "m_eta": m_eta(records),
        "epr": epr(records, memory),
        "decr": decr(records, memory),
    }
    if comet_scorer is not None:
        report["comet"] = comet_system(records, comet_scorer, reference_free=False)
    if comet_qe_scorer is not None:
        report["comet_qe"] = comet_system(records, comet_qe_scorer, reference_free=True)
    comet = report.get("comet", {}).get("score")
    report["ea_mt_score"] = harmonic_mean(report["m_eta"]["score"], comet)
    empty = {"score": None, "coverage": None}
    code, name = report["epr"].get("kind:code", empty), report["epr"].get("kind:name", empty)
    report["primary"] = {
        "epr_code": code["score"],
        "epr_code_coverage": code["coverage"],
        "epr_name": name["score"],
        "epr_name_coverage": name["coverage"],
        "decr_strict": report["decr"]["strict"],
        "decr_groups": report["decr"]["groups_evaluable"],
        "name_check": report["name_check"],
        "note": "epr_code is the primary EPR; epr_name is secondary (glossary only, or glossary shortcut + "
        "locate-and-verify); DECR is descriptive.",
    }
    return report


class CometScorer:
    """Segment scorer backed by an Unbabel COMET checkpoint (pip install unbabel-comet).

    Reference-based: Unbabel/wmt22-comet-da. Reference-free (QE): Unbabel/wmt22-cometkiwi-da (gated on Hugging Face;
    accept its licence first) or Unbabel/wmt20-comet-qe-da.
    """

    def __init__(self, model_name: str, *, batch_size: int = 16, gpus: int = 0):
        try:
            from comet import download_model, load_from_checkpoint
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("COMET needs the unbabel-comet package: pip install unbabel-comet") from exc
        self.model_name = model_name
        self.batch_size = batch_size
        self.gpus = gpus
        self._model = load_from_checkpoint(download_model(model_name))

    def __call__(self, items: list[dict]) -> list[float]:
        output = self._model.predict(items, batch_size=self.batch_size, gpus=self.gpus, progress_bar=False)
        return list(output.scores)
