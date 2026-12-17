"""Find, in an EN sentence, the phrase that translates a VI entity, and check that it really is its translation.

Used twice: on the human VLSP translation (to rebuild the glossary and the bilingual tier from real translations)
and on MT output (EPR on names). Two finders share the same verification:

- NerSpanFinder: an NER model (M1) proposes EN spans; LaBSE picks the one closest to the VI entity.
- LLM extraction (prompt_for_llm / parse_llm_answer): an instruction model copies the phrase; it must be a substring.

verify_pair applies the rules a similarity score is weak at: administrative level (tỉnh/provincial, huyện/district,
xã/commune, trung ương/central, tối cao/supreme), place names, document numbers, document type, and a title leaking
into the EN phrase (reuses the glossary EN checks).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Callable, Sequence

from legalner_zero.v2.glossary_clean import _DOC_TYPES, en_is_code_only, en_violations, expected_en_doc_type
from legalner_zero.v2.guideline_verifier import DOC_CODE_RE, _normalize_doc_code, _normalize_text

NerFn = Callable[[str], list[dict]]  # text -> [{"start", "end", "text", "label", "score"}]
EmbedFn = Callable[[list[str]], "object"]  # texts -> L2-normalized embeddings (numpy array)

# VI level word -> EN pattern. "xã hội" (society) is not a commune and "trực thuộc trung ương" (centrally run)
# is part of the province level. See verify_pair for which differences count.
_LEVELS = (
    ("province", r"(?:cấp\s+)?tỉnh|thành\s+phố\s+trực\s+thuộc\s+trung\s+ương", r"provinc\w*|provincial|centrally[- ]run"),
    ("district", r"(?:cấp\s+)?huyện|quận", r"district\w*"),
    ("commune", r"(?:cấp\s+)?xã(?!\s+hội)|phường|thị\s+trấn", r"commune\w*|communal|wards?|township"),
    ("central", r"(?<!thuộc )trung\s+ương", r"central(?!ly)"),
    ("supreme", r"tối\s+cao", r"supreme"),
)
_VI_LETTERS_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]")
_TITLE_OF_RE = re.compile(
    r"(?i)\b(?:leaders?|directors?(?:[- ]general)?|heads?|chiefs?|chairm[ae]n|chairpersons?|presidents?|commanders?|"
    r"ministers?|deputy|deputies|inspectors?)\s+of\b"
)
_YEAR_RE = re.compile(r"(?<!\d)(?:1[89]|20)\d\d(?!\d)")
_ARTICLES_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)

# VI head of a body name -> EN words one of which its translation must contain. Longest head first; a VI name with
# no listed head is not checked. Catches the nearest-but-wrong body (Sở Tư pháp -> Ministry of Justice).
_BODY_HEADS = (
    ("tổng cục", r"general\s+department|general|directorate|administration|department"),
    ("chi cục", r"sub-?department|branch|department|office|division|agency"),
    ("cục", r"department|agency|administration|office|authority|bureau|directorate|division"),
    ("bộ đội biên phòng", r"border"),
    ("bộ tư lệnh", r"command\w*|headquarters"),
    ("bộ", r"ministry|ministries|ministerial"),
    ("sở", r"department|service|office"),
    ("văn phòng", r"office|secretariat|bureau"),
    ("phòng", r"section|office|division|department|bureau|unit"),
    ("vụ", r"department|division|office|bureau"),
    ("ủy ban nhân dân", r"people'?s committee|committee"),
    ("ủy ban", r"committee|commission|board"),
    ("hội đồng nhân dân", r"people'?s council|council"),
    ("hội đồng", r"council|board|committee"),
    ("tòa án", r"court|tribunal"),
    ("viện kiểm sát", r"procura\w*"),
    ("công an", r"police|public security"),
    ("cảnh sát", r"police|guard"),
    ("ngân hàng", r"bank"),
    ("kho bạc", r"treasur\w*"),
    ("chính phủ", r"government|cabinet"),
    ("quốc hội", r"national assembly|parliament"),
    ("thanh tra", r"inspector\w*|inspection"),
    ("hải quan", r"customs"),
    ("cơ quan", r"agenc\w*|office|authorit\w*|body|bodies|organ\w*|service|department"),
)


def _strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text.replace("Đ", "D").replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def levels_vi(vi: str) -> set[str]:
    norm = _normalize_text(vi)
    return {name for name, vi_re, _ in _LEVELS if re.search(rf"(?<![^\W\d_])(?:{vi_re})(?![^\W\d_])", norm)}


_IMPLIED_LEVELS = (("province", r"^(?:sở|chi\s+cục)\s"), ("district", r"^phòng\s"))


def implied_levels_vi(vi: str) -> set[str]:
    """Levels a VI body name implies without saying them: Sở/Chi cục are provincial, Phòng is district-level."""
    norm = _normalize_text(vi).strip()
    return {name for name, pattern in _IMPLIED_LEVELS if re.search(pattern, norm)}


def body_head_en(vi: str) -> str | None:
    """EN head pattern for the VI body name ("Bộ Tư pháp" -> "ministry|..."), None when the head is not listed."""
    norm = _normalize_text(vi).replace("uỷ", "ủy").replace("toà", "tòa").strip()
    for head, en_re in _BODY_HEADS:
        if re.match(rf"{head}(?![^\W\d_])", norm):
            return en_re
    return None


_EN_FILLER = {"the", "of", "and", "for", "on", "a", "an", "s", "vietnam", "vietnamese", "viet", "nam"}
# VI words that add nothing a translation must name: the people's / state / Vietnam, level and linking words.
_VI_GENERIC = {"nhân", "dân", "nhà", "nước", "việt", "nam", "cấp", "tỉnh", "huyện", "xã", "phường", "thị", "trấn",
               "quận", "trung", "ương", "tối", "cao", "và", "của", "số", "năm", "ngày", "tháng", "nước", "cộng", "hòa",
               "hoà", "chủ", "nghĩa", "hội"}


def _vi_head(vi: str, label: str) -> tuple[str, str] | None:
    norm = _normalize_text(vi).replace("uỷ", "ủy").replace("toà", "tòa").strip()
    table = _DOC_TYPES if label == "VAN_BAN" else _BODY_HEADS
    for head, en_re in table:
        if re.match(rf"{head}(?![^\W\d_])", norm):
            return norm[len(head):], en_re
    return None


def head_only(vi: str, label: str, en: str) -> bool:
    """EN names only the kind of body or document ("Ministry", "Code") while the VI name says which one:
    "Bộ Thủy lợi" -> "Ministry". Generic VI words (nhân dân, nhà nước, levels) need no EN counterpart, so
    "Ủy ban nhân dân" -> "People's Committee" and "Chính phủ" -> "Government" pass."""
    found = _vi_head(vi, label)
    if found is None or re.search(r"\d", en):
        return False
    vi_rest, en_re = found
    vi_content = [w for w in re.findall(r"[^\W\d_]+", vi_rest) if w not in _VI_GENERIC]
    en_rest = re.sub(rf"\b(?:{en_re})\w*", " ", en.casefold().replace("’", "'"))
    en_content = [w for w in re.findall(r"[^\W_]+", en_rest)
                  if w not in _EN_FILLER and w not in {"people", "state", "national"}]
    return bool(vi_content) and not en_content


_FUSED_TITLE_RE = re.compile(
    r"(?i)^(?:(?:the\s+)?(?:minister|director(?:[- ]general)?|chief\s+justice|chief\s+procurator|prosecutor[- ]general|"
    r"president|chairman|chairperson|head|commander|chief\s+inspector)\s+of\s+(?:the\s+)?(?P<rest>.+)|"
    r"(?P<rest2>.+?)\s+minister)$"
)


def fused_title_body(vi: str, en: str) -> bool:
    """The output names the body through its head's title: "Bộ trưởng Bộ Tư pháp" -> "Minister of Justice",
    "Justice Minister". Not a glossary translation of "Bộ Tư pháp", but the body is not lost (EPR only)."""
    m = _FUSED_TITLE_RE.match(clean_en_span(en))
    if not m:
        return False
    rest = (m.group("rest") or m.group("rest2") or "").casefold()
    found = _vi_head(vi, "CO_QUAN")
    if found is None:
        return False
    vi_content = [w for w in re.findall(r"[^\W\d_]+", found[0]) if w not in _VI_GENERIC]
    return bool(vi_content) and bool(re.search(r"[^\W\d_]{3,}", rest))


# Body words that tell which body a name is about wherever they stand in it ("cơ quan Công an cấp tỉnh" is police,
# not "provincial tax office"; "Văn phòng Chính phủ" is the Government's office).
_INNER_BODY_WORDS = (
    ("công an", r"police|public security|security"),
    ("cảnh sát", r"police|guard"),
    ("hải quan", r"customs"),
    ("thuế", r"tax\w*"),
    ("kho bạc", r"treasur\w*"),
    ("tòa án", r"court|tribunal"),
    ("viện kiểm sát", r"procura\w*"),
    ("quốc hội", r"national assembly|parliament"),
    ("chính phủ", r"government|cabinet|prime minister"),
    ("ngân hàng", r"bank"),
)


def inner_body_mismatch(vi: str, en: str) -> bool:
    norm = _normalize_text(vi).replace("toà", "tòa")
    en_norm = en.casefold().replace("’", "'")
    return any(re.search(rf"(?<![^\W\d_]){word}(?![^\W\d_])", norm) and not re.search(rf"\b(?:{en_re})", en_norm)
               for word, en_re in _INNER_BODY_WORDS)


def body_type_mismatch(vi: str, en: str) -> bool:
    en_re = body_head_en(vi)
    return en_re is not None and not re.search(rf"\b(?:{en_re})", en.casefold().replace("’", "'"))


_WORD_RE = re.compile(r"[^\W_][\w'’./-]*")
_RIGHT_LINKS = {"of", "for", "on"}
_RIGHT_STOP = {"shall", "must", "may", "is", "are", "was", "has", "have", "will", "which", "who", "that", "to", "with",
               "within", "under", "by", "at", "from", "where", "when", "as", "or", "and", "dated", "no", "no.",
               "socialist"}


_LEFT_STOP = _RIGHT_STOP | {"the", "a", "an", "of", "for", "on", "in", "its", "their", "his", "her", "this", "these",
                            "such", "all", "each", "every", "other", "any", "be", "been", "being", "not", "if", "than",
                            "via", "through", "between", "upon", "into", "about", "against", "per", "following",
                            "president", "chairman", "chairperson", "director", "minister", "head", "chief", "officer",
                            "officers", "officials", "staff", "representative", "representatives", "website"}


_DOC_CLAUSE_WORDS = {"amended", "amending", "supplemented", "guiding", "detailing", "issued", "providing", "promulgated",
                     "regulating", "prescribing", "stipulating", "replacing", "replaced", "elaborating"}


def _is_left_modifier(word: str) -> bool:
    w = word.replace("’", "'").lower()
    return w not in _LEFT_STOP and not any(ch.isdigit() for ch in w)


def _head_candidates(vi: str, en_text: str, label: str = "CO_QUAN") -> list[dict]:
    """Phrases around each EN head word the VI head maps to (NER often misses "Government", "commune-level People's
    Committee" or "Civil Code"): the head with 0-5 left modifiers, with and without an of/for/on chain (a document
    name may run on in lowercase: "Ordinance on Handling administrative violations 2008", so every word of its chain
    is a possible end). LaBSE and verify_pair choose among them."""
    doc = label == "VAN_BAN"
    en_re = expected_en_doc_type(vi) if doc else body_head_en(vi)
    if en_re is None:
        return []
    right_stop = (_RIGHT_STOP - {"no", "no.", "dated", "and", "socialist"}) | _DOC_CLAUSE_WORDS if doc else _RIGHT_STOP
    lowered = en_text.lower().replace("’", "'")
    words = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(en_text)]
    out: list[dict] = []
    for i, (start, _, _) in enumerate(words):
        if i and words[i - 1][1] == start:
            continue
        m = re.match(rf"(?:{en_re})\w*", lowered[start:])
        if not m:
            continue
        head_end = max(k for k in range(i, len(words)) if words[k][0] < start + m.end())
        ends = [head_end]
        if not re.search(r"'s?$", lowered[words[head_end][0] : words[head_end][1]]):
            j, right = head_end + 1, head_end
            while j < len(words) and j - head_end <= 12:
                w = words[j][2].lower()
                if re.search(r"[,;:()]", en_text[words[j - 1][1] : words[j][0]]) or w in right_stop:
                    break
                if doc:
                    if w not in _RIGHT_LINKS and w not in {"the", "and"}:
                        ends.append(j)
                    j += 1
                    continue
                if j == right + 1 and w not in _RIGHT_LINKS and not words[j][2][:1].isupper() and right == head_end:
                    break  # after the head, only "of/for/on ..." or a capitalized word continues the name
                if w not in _RIGHT_LINKS and w != "the":
                    if right > head_end and words[right][2][:1].isupper() and not words[j][2][:1].isupper():
                        break  # "Ministry of Finance apply ...": a lowercase word after a capitalized name ends it
                    right = j
                j += 1
            if right > head_end and not doc:
                ends.append(right)
        lefts = [i]
        k = i
        while k > 0 and i - k < 5 and (_is_left_modifier(words[k - 1][2]) or (doc and re.fullmatch(r"(?:1[89]|20)\d\d",
                                                                                                words[k - 1][2]))) \
                and not re.search(r"[,;:()]", en_text[words[k - 1][1] : words[k][0]]):
            k -= 1
            lefts.append(k)
        for left in lefts:
            for right in ends:
                begin, finish = words[left][0], words[right][1]
                possessive = re.search(r"['’]s?$", en_text[begin:finish])
                if possessive and right == head_end:
                    finish = begin + possessive.start()
                out.append({"start": begin, "end": finish, "text": en_text[begin:finish], "label": label,
                            "score": 0.0})
    return out


def levels_en(en: str) -> set[str]:
    norm = en.casefold()
    return {name for name, _, en_re in _LEVELS if re.search(rf"\b(?:{en_re})\b", norm)}


def place_names(vi: str) -> list[str]:
    """Capitalized words after a place-level word ("tỉnh Đồng Nai" -> ["dong", "nai"]), accents removed."""
    parts = re.split(r"(?i)(?<![^\W\d_])(?:tỉnh|thành phố|huyện|quận|xã|phường|thị trấn)(?![^\W\d_])", vi, maxsplit=1)
    if len(parts) < 2:
        return []
    return [_strip_accents(w).casefold() for w in re.findall(r"[^\W\d_]+", parts[1]) if w[:1].isupper()]


def clean_en_span(text: str) -> str:
    return _ARTICLES_RE.sub("", re.sub(r"\s+", " ", text).strip(" ,;.:\"'“”‘’()"))


def verify_pair(vi: str, label: str, en: str) -> list[str]:
    """Reasons why `en` is not a translation of `vi`; empty when it passes."""
    reasons: list[str] = []
    if not en.strip():
        return ["empty"]
    vi_codes = [_normalize_doc_code(c) for c in DOC_CODE_RE.findall(vi)]
    en_norm_code = re.sub(r"\s*([/-])\s*", r"\1", _normalize_doc_code(en))
    if vi_codes and not all(re.sub(r"\s*([/-])\s*", r"\1", c) in en_norm_code for c in vi_codes):
        reasons.append("code_mismatch")
    if label == "CO_QUAN":
        # A level named in VI must be in EN. EN may add a level only when the VI name implies it
        # (Sở Y tế -> Department of Health of province); "Ủy ban nhân dân" -> "Provincial ..." still fails.
        lv, le = levels_vi(vi), levels_en(en)
        if (lv - le) or (le - lv - implied_levels_vi(vi)):
            reasons.append("level_mismatch")
        if body_type_mismatch(vi, en):
            reasons.append("body_type_mismatch")
        elif inner_body_mismatch(vi, en):
            reasons.append("inner_body_mismatch")
        en_plain = _strip_accents(en).casefold()
        if any(name not in en_plain for name in place_names(vi)):
            reasons.append("place_missing")
    if _VI_LETTERS_RE.search(en):
        reasons.append("not_english")  # a few source rows hold the VI text in the EN column
    if label == "CO_QUAN" and _TITLE_OF_RE.search(en):
        reasons.append("title_leak")  # "Team leaders of professional teams of ...", "Directors of ..."
    if head_only(vi, label, en):
        reasons.append("head_only")
    if label == "VAN_BAN":
        vi_years, en_years = set(_YEAR_RE.findall(vi)), set(_YEAR_RE.findall(en))
        if vi_years and en_years and not vi_years & en_years:
            reasons.append("year_mismatch")  # "Pháp lệnh ... năm 2008" is not "... 2002"
    reasons.extend(r.removeprefix("en:") for r in en_violations(vi, en, label)
                   if r != "en:number_missing" and r.removeprefix("en:") not in reasons)
    return reasons


@dataclass
class SpanResult:
    status: str  # found | rejected | no_candidate | no_en_text
    en: str = ""
    start: int = -1
    end: int = -1
    similarity: float | None = None
    reasons: list[str] = field(default_factory=list)
    candidates: int = 0

    def as_dict(self) -> dict:
        return {"status": self.status, "en": self.en, "start": self.start, "end": self.end,
                "similarity": None if self.similarity is None else round(self.similarity, 4),
                "reasons": self.reasons, "candidates": self.candidates}


def _code_candidates(vi: str, en_text: str) -> list[dict]:
    """A document number in the EN text is a VAN_BAN candidate even if NER missed it."""
    out = []
    for code in DOC_CODE_RE.findall(vi):
        target = re.sub(r"\s*([/-])\s*", r"\1", _normalize_doc_code(code))
        norm = _normalize_doc_code(en_text)
        idx = norm.find(target)
        if idx >= 0:
            out.append({"start": idx, "end": idx + len(target), "text": en_text[idx : idx + len(target)],
                        "label": "VAN_BAN", "score": 1.0, "kind": "code"})
    return out


def _dot(u, v) -> float:
    if hasattr(u, "shape") and hasattr(v, "shape"):
        return float(u @ v)
    return float(sum(float(x) * float(y) for x, y in zip(u, v)))


_CONJUNCT_RE = re.compile(r"^\s*(?:and|&|và)\s+[^\W\d_][\w'’-]*(?:\s+[^\W\d_][\w'’-]*){0,3}$", re.IGNORECASE)


def prefer_longer(chosen: tuple, scored: Sequence[tuple], passes: Callable[[float, dict, object], list[str]],
                  margin: float = 0.02) -> tuple:
    """LaBSE often scores a name cut at its conjunction a little higher than the whole one ("Law on topography" over
    "Law on topography and cartography", "Luật Đo đạc" over "Luật Đo đạc và bản đồ"). Take the longest candidate that
    starts where the chosen one starts, adds only "and/&/và" plus at most four words, scores within `margin` and
    passes the checks. Any other extension (a verb, a clause) is left to LaBSE."""
    sim, cand, _ = chosen
    best = chosen
    for sim2, cand2, vec2 in scored:
        if sim2 < sim - margin:
            break
        if (cand2["start"] == cand["start"] and cand2["end"] > best[1]["end"]
                and _CONJUNCT_RE.match(cand2["text"][cand["end"] - cand["start"]:])
                and not passes(sim2, cand2, vec2)):
            best = (sim2, cand2, vec2)
    return best


def snap_to_ner(chosen: tuple, scored: Sequence[tuple], passes: Callable[[float, dict, object], list[str]],
                min_similarity: float) -> tuple:
    """A phrase built by the rules (score 0: head or code candidate) can stop mid-name ("Bộ Nông nghiệp và Môi",
    "Office of Industrial Property"). When NER proposed a span over it (overlap at least half the longer) that is
    similar enough and passes the checks, take NER's boundaries (the highest-scoring such span)."""
    sim, cand, _ = chosen
    if cand.get("score") and cand.get("kind") != "code":
        return chosen
    best = None
    for sim2, cand2, vec2 in scored:
        if not cand2.get("score") or cand2.get("kind") == "code" or sim2 < min_similarity:
            continue
        overlap = min(cand["end"], cand2["end"]) - max(cand["start"], cand2["start"])
        if overlap >= 0.5 * max(cand["end"] - cand["start"], cand2["end"] - cand2["start"]) \
                and (best is None or cand2["score"] > best[1]["score"]) and not passes(sim2, cand2, vec2):
            best = (sim2, cand2, vec2)
    return best or chosen


_POSSESSIVE_END_RE = re.compile(r"['’][sS]?$")


_LEADING_TRIM_RE = re.compile(
    r"^(?:[\s,;.:\"'“”‘’()]+|(?:the|a|an|each|every|all|such|any|these|those|its|their|relevant)\s+)+", re.IGNORECASE)
_TRAILING_TRIM_RE = re.compile(r"(?:['’][sS]?)?[\s,;.:\"'“”‘’()]*$")


def trim_possessive(cand: dict) -> dict:
    """Shrink the span itself, not only its cleaned text: edge punctuation, a leading article or determiner ("The
    private notary office", "Each provincial People's Committee") and a possessive ("Government’s") go."""
    text = cand["text"]
    lead = _LEADING_TRIM_RE.match(text)
    begin = lead.end() if lead else 0
    end = _TRAILING_TRIM_RE.search(text, begin).start()
    if end <= begin or (begin, end) == (0, len(text)):
        return cand
    return {**cand, "start": cand["start"] + begin, "end": cand["start"] + end, "text": text[begin:end]}


def content_key(vi: str) -> frozenset[str]:
    """Words that tell one body or document from another: generic and level words removed, so "Ủy ban nhân dân tỉnh"
    and "Ủy ban nhân dân cấp tỉnh" share a key while "Bộ Tư pháp" and "Sở Tư pháp" do not."""
    return frozenset(w for w in re.findall(r"[^\W_]+", _normalize_text(vi)) if w not in _VI_GENERIC)


def _same_or_nested(a: frozenset, b: frozenset) -> bool:
    """A rival holding this name ("Cơ quan phòng, chống khủng bố Bộ Công an" for "Bộ Công an"), or held by it, is the
    same body with more or less said: not a rival."""
    return a <= b or b <= a


class ContrastIndex:
    """Rival names of the same label, to ask "is this phrase closer to my name than to any other name?".

    `key_fn` maps a name to its content words; rivals whose key holds, or is held by, the query's key are the same
    entity said with more or less words and are skipped. With numpy embeddings the search is one matrix product per
    query, then the top rivals are checked for nesting (fast with tens of thousands of rivals).
    """

    def __init__(self, names: Sequence[tuple[str, str]], embed: EmbedFn, key_fn: Callable[[str], frozenset],
                 keep: Callable[[str], bool] = lambda name: True, top_k: int = 50):
        self.embed, self.key_fn, self.top_k = embed, key_fn, top_k
        seen: set[tuple[frozenset, str]] = set()
        self.items: list[tuple[str, frozenset, str]] = []
        for name, label in names:
            key = (key_fn(name), label)
            if key[0] and key not in seen and keep(name):
                seen.add(key)
                self.items.append((name, key[0], label))
        self._vecs = None
        self._by_label: dict[str, tuple] = {}

    def __bool__(self) -> bool:
        return bool(self.items)

    def _prepare(self) -> None:
        if self._vecs is not None:
            return
        self._vecs = self.embed([c[0] for c in self.items])
        if hasattr(self._vecs, "shape"):
            import numpy as np

            vecs = np.asarray(self._vecs, dtype=np.float32)
            for label in {c[2] for c in self.items}:
                idx = np.array([i for i, c in enumerate(self.items) if c[2] == label])
                self._by_label[label] = (idx, vecs[idx])

    def best(self, name: str, label: str, vec) -> tuple[float, str | None]:
        """Highest similarity of `vec` to a rival of `name` with the same label."""
        if not self.items:
            return -1.0, None
        self._prepare()
        own = self.key_fn(name)
        if self._by_label or hasattr(self._vecs, "shape"):
            import numpy as np

            if label not in self._by_label:
                return -1.0, None
            idx, mat = self._by_label[label]
            sims = mat @ np.asarray(vec, dtype=np.float32)
            k = min(self.top_k, len(sims))
            top = np.argpartition(-sims, k - 1)[:k]
            for j in top[np.argsort(-sims[top])]:
                item = self.items[int(idx[j])]
                if not _same_or_nested(item[1], own):
                    return float(sims[j]), item[0]
            return -1.0, None
        best, best_name = -1.0, None
        for (cname, ckey, clabel), cvec in zip(self.items, self._vecs):
            if clabel != label or _same_or_nested(ckey, own):
                continue
            sim = _dot(vec, cvec)
            if sim > best:
                best, best_name = sim, cname
        return best, best_name


class NerSpanFinder:
    """NER proposes, LaBSE picks, rules verify.

    With `contrast` (VI names with their labels, e.g. every glossary and silver entity), a candidate must also be at
    least as close to this VI name as to any other name of the same label (minus `contrast_margin`): rules see that
    "Ministry of Finance" is a ministry, not that it is not "Bộ Tư pháp"; "Bộ Tài chính" is closer to it.
    """

    def __init__(self, ner: NerFn, embed: EmbedFn, *, min_similarity: float = 0.5,
                 contrast: Sequence[tuple[str, str]] = (), contrast_margin: float = 0.02,
                 extra_checks: Sequence[Callable[[str, str, str], list[str]]] = ()):
        self.extra_checks = tuple(extra_checks)  # (vi, label, en) -> reasons, after verify_pair
        self.ner = ner
        self.embed = embed
        self.min_similarity = min_similarity
        self.contrast_margin = contrast_margin
        # English text in the VI column is no rival name
        self._contrast = ContrastIndex(contrast, embed, content_key, keep=lambda vi: bool(_VI_LETTERS_RE.search(vi)))

    def _contrast_best(self, vi: str, label: str, vec) -> tuple[float, str | None]:
        return self._contrast.best(vi, label, vec)

    def _passes(self, vi: str, label: str, sim: float, cand: dict, vec) -> list[str]:
        en = clean_en_span(cand["text"])
        reasons = verify_pair(vi, label, en)
        for check in self.extra_checks:
            reasons += [r for r in check(vi, label, en) if r not in reasons]
        if not reasons and self._contrast:
            other, _ = self._contrast_best(vi, label, vec)
            if other > sim + self.contrast_margin:
                reasons = ["closer_to_other_entity"]
        return reasons

    def candidates(self, vi: str, label: str, en_text: str) -> list[dict]:
        cands = [c for c in self.ner(en_text) if c["label"] == label]
        seen = {(c["start"], c["end"]) for c in cands}
        for c in _head_candidates(vi, en_text, label):
            if (c["start"], c["end"]) not in seen:
                seen.add((c["start"], c["end"]))
                cands.append(c)
        if label == "VAN_BAN":
            covered = [(c["start"], c["end"]) for c in cands]
            for code in _code_candidates(vi, en_text):
                if not any(s <= code["start"] and code["end"] <= e for s, e in covered):
                    cands.append(code)
        return cands

    def find_many(self, items: Sequence[tuple[str, str, str]]) -> list[SpanResult]:
        """items: (vi, label, en_text). Batches the embedding calls."""
        cand_lists = [self.candidates(vi, label, en) if en.strip() else [] for vi, label, en in items]
        texts: list[str] = []
        for (vi, _, _), cands in zip(items, cand_lists):
            texts.append(vi)
            texts.extend(clean_en_span(c["text"]) for c in cands)
        emb = self.embed(texts) if texts else []
        results: list[SpanResult] = []
        k = 0
        for (vi, label, en_text), cands in zip(items, cand_lists):
            vi_vec = emb[k]
            cand_vecs = emb[k + 1 : k + 1 + len(cands)]
            k += 1 + len(cands)
            if not en_text.strip():
                results.append(SpanResult("no_en_text"))
                continue
            if not cands:
                results.append(SpanResult("no_candidate"))
                continue
            scored = sorted(
                ((_dot(vi_vec, vec), c, vec) for vec, c in zip(cand_vecs, cands)), key=lambda t: -t[0]
            )
            # The most similar candidate that passes the checks; if none does, report why the top one failed.
            # ("Bộ đội Biên phòng" in "Border Guard, Marine Police": LaBSE may prefer "Marine Police".)
            chosen = None
            for sim, cand, vec in scored:
                if sim < self.min_similarity:
                    break
                if not self._passes(vi, label, sim, cand, vec):
                    chosen = (sim, cand, vec)
                    break
            if chosen:
                check = lambda s_, c_, v_: self._passes(vi, label, s_, c_, v_)  # noqa: E731
                chosen = snap_to_ner(prefer_longer(chosen, scored, check), scored, check, self.min_similarity)
            sim, best, best_vec = chosen or scored[0]
            best = trim_possessive(best)
            en = clean_en_span(best["text"])
            reasons = self._passes(vi, label, sim, best, best_vec)
            if sim < self.min_similarity:
                reasons = ["low_similarity", *reasons]
            status = "found" if not reasons else "rejected"
            results.append(SpanResult(status, en, best["start"], best["end"], sim, reasons, len(cands)))
        return results


# ---------------------------------------------------------------- LLM extraction

LLM_SYSTEM = (
    "You align Vietnamese legal entity names with an English translation. Answer with a JSON object only."
)


def prompt_for_llm(vi_sentence: str, vi_entity: str, label: str, en_text: str) -> str:
    kind = "government agency or official organization" if label == "CO_QUAN" else "legal document"
    return (
        f"Vietnamese sentence:\n{vi_sentence}\n\n"
        f"Entity ({kind}): {vi_entity}\n\n"
        f"English translation:\n{en_text}\n\n"
        "Copy, character for character, the shortest phrase of the English translation that translates exactly "
        "this entity (not a title such as Minister or Chairman, not an article number). If the English translation "
        'does not contain it, use null. Reply as {"en": "<phrase or null>"}.'
    )


def parse_llm_answer(answer: str, en_text: str) -> tuple[str | None, str]:
    """Return (phrase, status). The phrase must occur in en_text, otherwise it is a hallucination."""
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    if not match:
        return None, "unparsable"
    try:
        import json

        value = json.loads(match.group(0)).get("en")
    except (ValueError, AttributeError):
        return None, "unparsable"
    if value in (None, "", "null"):
        return None, "none"
    value = str(value).strip()
    if value not in en_text:
        lowered = en_text.casefold().find(value.casefold())
        if lowered < 0:
            return None, "not_in_text"
        value = en_text[lowered : lowered + len(value)]
    return clean_en_span(value), "found"
