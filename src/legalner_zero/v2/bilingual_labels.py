"""Bilingual entity labels from a human translation, in both directions (VI->EN and EN->VI).

Per aligned bead (VI sentences <-> EN sentences, bitext_align):
- VI->EN: every VI entity (M1 on the VI side) looks for its EN phrase (en_span_finder.NerSpanFinder);
- EN->VI: every EN entity (M1 on the EN side) looks for its VI phrase (ViSpanFinder, below), with the same checks
  (verify_pair) and a contrast check against other EN names;
- merge_bead joins both: a pair found from both sides is the most reliable; an entity found only from the other side is
  one the NER of its own side missed.

None of this reads silver. The labels are machine-made: a reviewed sample says how far to trust them.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Callable, Sequence

from legalner_zero.v2.en_span_finder import (
    _EN_FILLER,
    _VI_GENERIC,
    ContrastIndex,
    EmbedFn,
    NerFn,
    SpanResult,
    _code_candidates,
    _dot,
    _VI_LETTERS_RE,
    _vi_head,
    prefer_longer,
    clean_en_span,
    snap_to_ner,
    verify_pair,
)
from legalner_zero.v2.guideline_verifier import _normalize_text

# EN head -> VI heads that may start the VI name. Longest EN head first.
_EN_TO_VI_HEADS = (
    (r"people'?s committee", "ủy ban nhân dân|uỷ ban nhân dân|ubnd"),
    (r"people'?s council", "hội đồng nhân dân|hđnd"),
    (r"people'?s procura\w*|procura\w*", "viện kiểm sát"),
    (r"court", "tòa án|toà án"),
    (r"general department|directorate", "tổng cục"),
    (r"ministry|ministries", "bộ"),
    (r"border guard", "bộ đội biên phòng|bộ tư lệnh bộ đội biên phòng"),
    (r"coast guard|marine police", "cảnh sát biển|bộ tư lệnh cảnh sát biển"),
    (r"command\w*|headquarters", "bộ tư lệnh|bộ chỉ huy"),
    (r"government|cabinet", "chính phủ"),
    (r"national assembly", "quốc hội"),
    (r"police|public security", "công an|cảnh sát"),
    (r"bank", "ngân hàng"),
    (r"treasur\w*", "kho bạc"),
    (r"customs", "hải quan|cục hải quan|chi cục hải quan"),
    (r"inspector\w*|inspection", "thanh tra"),
    (r"sub-?department|branch", "chi cục"),
    (r"department|agency|administration|bureau|authority|service", "cục|sở|vụ|phòng|chi cục|cơ quan"),
    (r"division|section", "phòng|vụ|ban"),
    (r"office", "văn phòng|phòng|cơ quan"),
    (r"committee|commission|board", "ủy ban|uỷ ban|ban"),
    (r"council", "hội đồng"),
    (r"federation|association|union", "liên đoàn|hội|đoàn"),
    (r"protocol", "nghị định thư"),
    (r"decree", "nghị định"),
    (r"resolution", "nghị quyết"),
    (r"circular", "thông tư"),
    (r"decision", "quyết định"),
    (r"directive", "chỉ thị"),
    (r"ordinance", "pháp lệnh"),
    (r"code", "bộ luật"),
    (r"law", "luật|bộ luật"),
    (r"constitution", "hiến pháp"),
    (r"convention", "công ước"),
    (r"agreement", "hiệp định|thỏa thuận|thoả thuận"),
    (r"treaty", "hiệp ước|điều ước"),
)
_VI_COMPOUND_HEADS = {"văn phòng", "tổng cục", "chi cục", "ủy ban", "bộ luật", "kho bạc", "hội đồng", "liên đoàn",
                      "công đoàn", "thanh tra", "nghị định", "quyết định", "chỉ thị"}
_VI_STOP = {"có", "được", "là", "theo", "tại", "để", "phải", "sẽ", "đã", "thì", "khi", "nếu", "cho", "trong", "đối",
            "với", "do", "bị", "này", "đó", "như", "mà", "các", "những", "từ", "đến", "trên", "dưới", "gửi", "báo",
            "chịu", "thực", "hướng", "quy", "ban", "ký"}
# A VI phrase that opens with a person's title names a person, not the body ("Bộ trưởng Bộ Tư pháp").
_VI_TITLES = (r"bộ trưởng|thứ trưởng|thủ tướng|phó|chủ tịch|giám đốc|tổng giám đốc|cục trưởng|tổng cục trưởng|"
              r"chi cục trưởng|vụ trưởng|chánh án|viện trưởng|chánh thanh tra|trưởng|thủ trưởng|người đứng đầu|"
              r"chủ nhiệm|tư lệnh|chỉ huy trưởng|đồn trưởng|đội trưởng|thẩm phán|kiểm sát viên|công chứng viên")
_VI_TITLE_START_RE = re.compile(rf"^(?:{_VI_TITLES})\b")
_VI_TITLE_BEFORE_RE = re.compile(rf"(?:^|\W)(?:{_VI_TITLES})\s*$")  # "Thủ tướng| Chính phủ": the body named by a title
_EN_GENERIC = {"the", "of", "and", "for", "on", "in", "a", "an", "s", "people", "provincial", "province", "provinces",
               "district", "districts", "commune", "communes", "communal", "level", "city", "cities", "municipal",
               "state", "national", "vietnam", "vietnamese", "viet", "nam", "socialist", "republic", "central",
               "centrally", "affiliated", "run"}
_WORD_RE = re.compile(r"[^\W_][\w'’./-]*")


def en_content_key(en: str) -> frozenset[str]:
    """EN counterpart of en_span_finder.content_key: the words that tell one body or document from another."""
    words = re.findall(r"[^\W_]+", en.casefold().replace("’", "'"))
    return frozenset(w[:-1] if len(w) > 4 and w.endswith("s") else w
                     for w in words if w not in _EN_GENERIC and not w.endswith("-level"))


_EN_NOT_CONTENT = _EN_GENERIC | {"or", "ward", "wards", "town", "towns", "township", "townships", "each", "all",
                                 "every", "relevant", "competent", "concerned", "level", "levels", "no",
                                 "dated", "january", "february", "march", "april", "may", "june", "july", "august",
                                 "september", "october", "november", "december", "government's", "governments"}


def length_mismatch(vi: str, label: str, en: str) -> list[str]:
    """A name and its translation say about as much. Past the head word (body or document type), generic, level, date
    and number words, EN may name at most one more thing than VI ("Ủy ban nhân dân cấp huyện" is not "People's Committee of the district signs the
    marriage certificates"); VI, counted in syllables, at most 1.5 times as many plus two."""
    found = _vi_head(vi, label)
    if found is None:
        return []
    vi_rest, en_re = found
    vi_rest = re.sub(r"\S*\d\S*", " ", vi_rest)  # document numbers and dates are checked elsewhere
    vi_n = len([w for w in re.findall(r"[^\W\d_]+", vi_rest) if w not in _VI_GENERIC and w not in {"số", "ngày"}])
    en_rest = re.sub(rf"\b(?:{en_re})\w*", " ", re.sub(r"\S*\d\S*", " ", en.casefold().replace("’", "'")))
    en_n = len([w for w in en_content_key(en_rest) if w not in _EN_NOT_CONTENT])
    if en_n > vi_n + 1:
        return ["en_longer_than_vi"]
    if vi_n > 1.5 * en_n + 2:
        return ["vi_longer_than_en"]
    return []


def en_generic_plural(vi: str, label: str, en: str) -> list[str]:
    """ "local governments" is no translation of "Chính phủ": a lowercase plural EN head names a kind of body, the VI
    name one body."""
    words = [w for w in re.findall(r"[^\W\d_][\w'’-]*", en)
             if w not in {"local", "the", "all", "relevant", "competent", "other", "such", "these", "those"}]
    if label != "CO_QUAN" or len(words) != 1 or en != en.lower() or not words[0].endswith("s"):
        return []
    return ["en_generic_plural"] if re.match(r"[^\W\d_]", vi) and vi[:1].isupper() else []


def vi_title_leak(vi: str) -> bool:
    return bool(_VI_TITLE_START_RE.match(_normalize_text(vi)))


def vi_head_candidates(en: str, vi_text: str, label: str) -> list[dict]:
    """VI phrases that start at a VI head matching the EN name's head ("Ministry of Justice" -> every "Bộ ...") and
    end at any of the next 14 words (stopping at punctuation or a verb-like stop word). LaBSE and the checks choose."""
    en_norm = en.casefold().replace("’", "'")
    heads = [vi_re for en_re, vi_re in _EN_TO_VI_HEADS if re.search(rf"\b(?:{en_re})", en_norm)]
    if not heads:
        return []
    pattern = re.compile(rf"(?<![^\W\d_])(?:{'|'.join(heads)})(?![^\W\d_])", re.IGNORECASE)
    words = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(vi_text)]
    starts = {w[0]: i for i, w in enumerate(words)}
    out: list[dict] = []
    for m in pattern.finditer(vi_text):
        i = starts.get(m.start())
        if i is None:
            continue
        if i and f"{words[i - 1][2]} {m.group(0)}".casefold().replace("uỷ", "ủy") in _VI_COMPOUND_HEADS:
            continue  # "phòng" of "Văn phòng", "cục" of "Tổng cục", "ban" of "Ủy ban" is no head
        head_last = max(k for k in range(i, len(words)) if words[k][0] < m.end())
        for j in range(head_last, min(len(words), head_last + 15)):
            if j > head_last:
                gap = vi_text[words[j - 1][1] : words[j][0]]
                word = words[j][2].casefold()
                nxt = words[j + 1][2].casefold() if j + 1 < len(words) else ""
                if re.search(r"[,;:()“”\"\n]", gap) or (word in _VI_STOP and not (
                        word == "ký" and words[j - 1][2].casefold() == "đăng")) or (
                        word == "cộng" and nxt in {"hòa", "hoà"}):  # the national motto after a header name
                    break  # "ký" (signs) stops the name, "đăng ký" (registration) does not
            end = words[j][1]
            text = vi_text[m.start() : end].rstrip(".")
            out.append({"start": m.start(), "end": m.start() + len(text), "text": text, "label": label, "score": 0.0})
    return out


def vi_head_only(vi: str, label: str, en: str) -> bool:
    """The VI phrase is only a head ("Bộ") while the EN name says which one ("Ministry of Justice")."""
    found = _vi_head(vi, label)
    if found is None:
        return False
    vi_rest, en_re = found
    if [w for w in re.findall(r"[^\W\d_]+", vi_rest) if w not in _VI_GENERIC] or re.search(r"\d", vi):
        return False
    en_rest = re.sub(rf"\b(?:{en_re})\w*", " ", en.casefold().replace("’", "'"))
    return bool([w for w in re.findall(r"[^\W_]+", en_rest)
                 if w not in _EN_FILLER and w not in {"people", "state", "national"} and not w.isdigit()])


def verify_vi_for_en(vi: str, label: str, en: str) -> list[str]:
    reasons = verify_pair(vi, label, en)
    if vi_head_only(vi, label, en):
        reasons.append("vi_head_only")
    reasons.extend(length_mismatch(vi, label, en))
    reasons.extend(en_generic_plural(vi, label, en))
    if label == "CO_QUAN" and vi_title_leak(vi) and "vi_title_leak" not in reasons:
        reasons.append("vi_title_leak")
    if not _VI_LETTERS_RE.search(vi) and re.search(r"[a-z]{4,}", vi) and not re.search(r"\d", vi):
        reasons.append("not_vietnamese")
    return reasons


class ViSpanFinder:
    """EN->VI: NER on the VI side and VI head phrases propose, LaBSE picks, verify_pair (roles swapped) checks, and the
    VI phrase must be at least as close to this EN name as to any other EN name of the same label."""

    def __init__(self, ner: NerFn, embed: EmbedFn, *, min_similarity: float = 0.5,
                 contrast: Sequence[tuple[str, str]] = (), contrast_margin: float = 0.02):
        self.ner, self.embed = ner, embed
        self.min_similarity, self.contrast_margin = min_similarity, contrast_margin
        self._contrast = ContrastIndex(contrast, embed, en_content_key,
                                       keep=lambda en: not _VI_LETTERS_RE.search(en))

    def candidates(self, en: str, label: str, vi_text: str) -> list[dict]:
        cands = [c for c in self.ner(vi_text) if c["label"] == label]
        seen = {(c["start"], c["end"]) for c in cands}
        extra = vi_head_candidates(en, vi_text, label)
        if label == "VAN_BAN":
            extra += _code_candidates(en, vi_text)
        for c in extra:
            if (c["start"], c["end"]) not in seen:
                seen.add((c["start"], c["end"]))
                cands.append(c)
        return cands

    def _passes(self, en: str, label: str, sim: float, cand: dict, vec) -> list[str]:
        reasons = verify_vi_for_en(cand["text"], label, en)
        if not reasons and self._contrast:
            other, _ = self._contrast.best(en, label, vec)
            if other > sim + self.contrast_margin:
                reasons = ["closer_to_other_entity"]
        return reasons

    def find_many(self, items: Sequence[tuple[str, str, str]]) -> list[SpanResult]:
        """items: (en name, label, vi_text). SpanResult.en holds the VI phrase."""
        cand_lists = [self.candidates(en, label, vi) if vi.strip() else [] for en, label, vi in items]
        texts: list[str] = []
        for (en, _, _), cands in zip(items, cand_lists):
            texts.append(en)
            texts.extend(c["text"] for c in cands)
        emb = self.embed(texts) if texts else []
        results: list[SpanResult] = []
        k = 0
        for (en, label, vi_text), cands in zip(items, cand_lists):
            en_vec, cand_vecs = emb[k], emb[k + 1 : k + 1 + len(cands)]
            k += 1 + len(cands)
            if not vi_text.strip():
                results.append(SpanResult("no_en_text"))
                continue
            if not cands:
                results.append(SpanResult("no_candidate"))
                continue
            scored = sorted(((_dot(en_vec, v), c, v) for v, c in zip(cand_vecs, cands)), key=lambda t: -t[0])
            chosen = None
            for sim, cand, vec in scored:
                if sim < self.min_similarity:
                    break
                if not self._passes(en, label, sim, cand, vec):
                    chosen = (sim, cand, vec)
                    break
            if chosen:
                check = lambda s_, c_, v_: self._passes(en, label, s_, c_, v_)  # noqa: E731
                chosen = snap_to_ner(prefer_longer(chosen, scored, check), scored, check, self.min_similarity)
            sim, best, best_vec = chosen or scored[0]
            reasons = self._passes(en, label, sim, best, best_vec)
            if sim < self.min_similarity:
                reasons = ["low_similarity", *reasons]
            results.append(SpanResult("found" if not reasons else "rejected", best["text"], best["start"],
                                      best["end"], sim, reasons, len(cands)))
        return results


# ---------------------------------------------------------------- merging the two directions

def round_trip(queries: Sequence[tuple[str, str, str, str, int, int]], results: list[SpanResult], reverse,
               mutual_anchors: Sequence[Sequence[tuple[int, int]]] | None = None) -> dict[int, str]:
    """Second chance for a result rejected only by the contrast check (LaBSE puts "Ministry of Public Security" nearer
    "Bộ Quốc phòng" than "Bộ Công an"): run the other direction from the chosen phrase on the entity's own text.
    - "passed": the reverse passes every check and lands on the entity itself (overlap at least half the longer span);
    - "mutual": the reverse lands on the entity but is itself rejected only by the contrast check ("Luật Hộ tịch" and
      "Law on Civil Status", both nearer "Bộ luật Dân sự" for LaBSE); only when the forward phrase is one of
      mutual_anchors[i] (the other side's NER entities, e.g. of a well-aligned bead; overlap at least 0.9), so two
      names found independently pick each other. Kept apart so a review can measure it.

    queries[i] = (name, label, other_text, own_text, own_start, own_end); results[i] is the forward result and is
    replaced in place by a found result. Returns {index: "passed" | "mutual"}.
    """
    todo = [i for i, r in enumerate(results) if r.status == "rejected" and r.reasons == ["closer_to_other_entity"]]
    back = reverse.find_many([(results[i].en, queries[i][1], queries[i][3]) for i in todo]) if todo else []
    accepted: dict[int, str] = {}
    for i, b in zip(todo, back):
        s, e = queries[i][4], queries[i][5]
        if b.start < 0 or min(e, b.end) - max(s, b.start) < 0.5 * max(e - s, b.end - b.start):
            continue
        if b.status == "found":
            kind = "passed"
        elif b.reasons == ["closer_to_other_entity"] and mutual_anchors is not None and any(
                min(results[i].end, ae) - max(results[i].start, as_) >= 0.9 * max(results[i].end - results[i].start,
                                                                                ae - as_)
                for as_, ae in mutual_anchors[i]):
            kind = "mutual"
        else:
            continue
        r = results[i]
        results[i] = SpanResult("found", r.en, r.start, r.end, r.similarity, [], r.candidates)
        accepted[i] = kind
    return accepted


def one_name_per_span(names: Sequence[str], results: list[SpanResult], key_fn: Callable[[str], frozenset]) -> int:
    """Within one bead, two different names (different content keys: "Luật Căn cước", "Luật Hộ tịch") cannot both be
    the same phrase of the other side: the more similar keeps it, the others are rejected as span_taken. Same-key names
    (the same body said twice) may share it. Returns how many results were rejected."""
    taken = 0
    found = [i for i, r in enumerate(results) if r.status == "found"]
    for i in found:
        r = results[i]
        for j in found:
            o = results[j]
            if j == i or o.status != "found" or key_fn(names[i]) == key_fn(names[j]):
                continue
            if min(r.end, o.end) - max(r.start, o.start) > 0 and (
                    (o.similarity or 0) > (r.similarity or 0) or ((o.similarity or 0) == (r.similarity or 0) and j < i)):
                results[i] = SpanResult("rejected", r.en, r.start, r.end, r.similarity, ["span_taken"], r.candidates)
                taken += 1
                break
    return taken


_VI_DIACRITIC_RE = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.IGNORECASE)


def looks_vietnamese(text: str) -> bool:
    """Some rows hold Vietnamese in the English column: such a bead has no translation to label."""
    letters = sum(ch.isalpha() for ch in text)
    return letters >= 8 and len(_VI_DIACRITIC_RE.findall(text)) / letters > 0.05


def _attach(entities: list[dict], start: int, end: int, text: str, label: str, source: str) -> int:
    """Index of the entity of `label` that is the same span as [start, end) (overlap at least half the longer of the
    two); a new entity otherwise. A phrase that only touches an entity ("cơ quan thuế cấp tỉnh" and "Công an cấp
    tỉnh") is another name, not that entity."""
    best, best_overlap = -1, 0.0
    for i, e in enumerate(entities):
        if e["label"] != label:
            continue
        overlap = min(end, e["end"]) - max(start, e["start"])
        if overlap >= 0.5 * max(end - start, e["end"] - e["start"]) and overlap > best_overlap:
            best, best_overlap = i, overlap
    if best >= 0:
        return best
    entities.append({"start": start, "end": end, "text": text, "label": label, "score": None, "source": source})
    return len(entities) - 1


def merge_bead(vi_ents: Sequence[dict], en_ents: Sequence[dict], vi2en: Sequence[SpanResult],
               en2vi: Sequence[SpanResult]) -> dict:
    """Join both directions. Offsets are relative to the bead's VI and EN text.

    Returns {"vi": [...], "en": [...], "pairs": [...]}; each entity gets `source` (ner | from_en | from_vi), `status`
    (both | vi2en | en2vi | unmatched) and, when unmatched, the reasons its own direction gave.
    """
    vi = [{**e, "source": "ner"} for e in vi_ents]
    en = [{**e, "source": "ner"} for e in en_ents]
    links: dict[tuple[int, int], set[str]] = {}
    phrases: dict[tuple[int, int], dict] = {}  # the phrase a direction found, when it is not the entity's own span
    for i, res in enumerate(vi2en):
        vi[i]["reasons"] = list(res.reasons) if res.status != "found" else []
        vi[i]["direction_status"] = res.status
        vi[i]["match"] = res.as_dict()
        if res.status == "found":
            j = _attach(en, res.start, res.end, res.en, vi[i]["label"], "from_vi")
            links.setdefault((i, j), set()).add("vi2en")
            if (en[j]["start"], en[j]["end"]) != (res.start, res.end):
                phrases.setdefault((i, j), {})["vi2en"] = {"start": res.start, "end": res.end, "text": res.en}
    for j, res in enumerate(en2vi):
        en[j]["reasons"] = list(res.reasons) if res.status != "found" else []
        en[j]["direction_status"] = res.status
        en[j]["match"] = res.as_dict()
        if res.status == "found":
            i = _attach(vi, res.start, res.end, res.en, en[j]["label"], "from_en")
            links.setdefault((i, j), set()).add("en2vi")
            if (vi[i]["start"], vi[i]["end"]) != (res.start, res.end):
                phrases.setdefault((i, j), {})["en2vi"] = {"start": res.start, "end": res.end, "text": res.en}
    pairs = [{"vi": i, "en": j, "directions": sorted(d), "status": "both" if len(d) == 2 else next(iter(d)),
              **({"phrases": phrases[(i, j)]} if (i, j) in phrases else {})}
             for (i, j), d in sorted(links.items())]
    rank = {"both": 0, "vi2en": 1, "en2vi": 1}
    for side, key in ((vi, "vi"), (en, "en")):
        for idx, ent in enumerate(side):
            mine = [p for p in pairs if p[key] == idx]
            ent["status"] = min((p["status"] for p in mine), key=lambda s: rank[s]) if mine else "unmatched"
            ent["links"] = [p["en" if key == "vi" else "vi"] for p in mine]
    return {"vi": vi, "en": en, "pairs": pairs}


# ---------------------------------------------------------------- repeated names and known pairs (after merge_bead)

_PAIR_RANK = {"both": 0, "vi2en": 1, "en2vi": 1, "relinked": 2, "known_pair": 3}


def vi_key(text: str) -> str:
    return _normalize_text(text)


def en_key(text: str) -> str:
    return clean_en_span(text).casefold()


def known_pairs(pairs_unique: Sequence[dict], min_count: int = 5, min_docs: int = 3, min_both: int = 1,
                owner_ratio: float = 5.0) -> dict[tuple[str, str], set[str]]:
    """(VI key, label) -> EN keys, from train pairs accepted often enough: at least `min_count` mentions in at least
    `min_docs` documents, and found from both sides at least `min_both` times. A pair whose EN name belongs to another
    VI name (`owner_ratio` times as many mentions) is left out: "Bộ Quốc phòng ↔ Ministry of Public Security" comes
    from lists ("Bộ Quốc phòng, Bộ Công an") and must not spread."""
    owners: dict[tuple[str, str], Counter] = {}
    for p in pairs_unique:
        owners.setdefault((en_key(p["en"]), p["label"]), Counter())[vi_key(p["vi"])] += p["count"]
    known: dict[tuple[str, str], set[str]] = {}
    for p in pairs_unique:
        if p["count"] < min_count or p["docs"] < min_docs or p.get("status", {}).get("both", 0) < min_both:
            continue
        vk, ek = vi_key(p["vi"]), en_key(p["en"])
        mine = owners[(ek, p["label"])]
        if any(c >= owner_ratio * mine[vk] for v, c in mine.items() if v != vk):
            continue
        known.setdefault((vk, p["label"]), set()).add(ek)
    return known


def _monotone_match(pv: Sequence[float], pe: Sequence[float], skip: float = 0.5, max_gap: float = 1.0,
                    vi_skip: Sequence[float] | None = None) -> list[tuple[int, int]]:
    """Order-keeping matching of two position lists (relative positions in the bead, 0..1). With the defaults it pairs
    as many as it can (a pair never costs more than leaving both unpaired) and positions only decide which copy is the
    extra one: the k-th "Bộ Tư pháp" goes with the k-th "Ministry of Justice" unless one side has one copy more.
    `vi_skip` sets the cost of leaving each VI copy out."""
    n, m = len(pv), len(pe)
    vi_skip = vi_skip or [skip] * n
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for a in range(n + 1):
        for b in range(m + 1):
            c = cost[a][b]
            if c == inf:
                continue
            if a < n and c + vi_skip[a] < cost[a + 1][b]:
                cost[a + 1][b], back[a + 1][b] = c + vi_skip[a], "v"
            if b < m and c + skip < cost[a][b + 1]:
                cost[a][b + 1], back[a][b + 1] = c + skip, "e"
            gap = abs(pv[a] - pe[b]) if a < n and b < m else inf
            if gap <= max_gap and c + gap < cost[a + 1][b + 1]:
                cost[a + 1][b + 1], back[a + 1][b + 1] = c + gap, "m"
    out, a, b = [], n, m
    while a or b:
        step = back[a][b]
        if step == "m":
            out.append((a - 1, b - 1))
            a, b = a - 1, b - 1
        elif step == "v":
            a -= 1
        else:
            b -= 1
    return out[::-1]


def _name_occurrences(text: str, name: str, taken: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Whole-word occurrences of `name` (case as given) that overlap no labeled span and are not part of a longer
    capitalized name ("Government" in "Government Office", "Bộ Tư pháp" in "Bộ Tư pháp Hoa Kỳ")."""
    out, k = [], text.find(name) if name else -1
    while k != -1:
        end = k + len(name)
        whole = (k == 0 or not text[k - 1].isalnum()) and (end == len(text) or not text[end].isalnum())
        free = not any(min(end, te) - max(k, ts) > 0 for ts, te in taken)
        after = re.match(r"\s+(\w)", text[end:])
        before = re.search(r"(\w+)\s+$", text[:k])
        longer = bool(after and after.group(1).isupper()) or bool(
            before and before.group(1)[0].isupper() and before.group(1).casefold() not in ("the", "of", "by", "to"))
        if whole and free and not longer:
            out.append((k, end))
        k = text.find(name, k + 1)
    return out


def relink_bead(rec: dict, known: dict[tuple[str, str], set[str]] | None = None,
                doc_span: Callable[[str, int, int], tuple[int | None, int | None]] | None = None) -> int:
    """Re-pair the mentions of each name inside one merged bead (a record with vi_entities, en_entities, pairs).

    The finders return the first occurrence of a phrase, so a name said three times on both sides ends with every EN
    copy linked to the first VI copy and the other VI copies unmatched. Here every name pair of the bead (from the
    bead's own pairs, plus `known` train pairs whose VI name is in the bead) pairs its copies by relative position,
    keeping their order. When one side has more copies than the other labeled, the other side's text is searched for
    the same name string (_name_occurrences) and a found copy becomes an entity (source from_vi / from_en, `repeat`).
    A link the directions had found keeps its status; a new one is `relinked` (the bead itself pairs these two names
    elsewhere) or `known_pair` (only the train-wide table does). `doc_span(side, start, end)` gives document offsets
    for a new entity. Returns how many links changed.
    """
    if rec.get("excluded") or rec.get("en_untranslated"):
        return 0
    vi, en, pairs = rec["vi_entities"], rec["en_entities"], rec["pairs"]
    vlen, elen = max(len(rec["vi_text"]), 1), max(len(rec["en_text"]), 1)
    groups: dict[tuple[str, str], dict[str, str]] = {}  # (VI key, label) -> EN key -> "relinked" | "known_pair"
    for p in pairs:
        groups.setdefault((vi_key(vi[p["vi"]]["text"]), vi[p["vi"]]["label"]), {})[en_key(en[p["en"]]["text"])] = \
            "relinked"
    for e in vi:
        key = (vi_key(e["text"]), e["label"])
        for ek in (known or {}).get(key, ()):
            groups.setdefault(key, {}).setdefault(ek, "known_pair")
    old = {(p["vi"], p["en"]): p for p in pairs}
    new_links: dict[tuple[int, int], dict] = {}
    drop: set[tuple[int, int]] = set()
    used_vi: set[int] = set()
    used_en: set[int] = set()
    for (vk, label), ens in groups.items():
        vm = [i for i, e in enumerate(vi) if i not in used_vi and e["label"] == label and vi_key(e["text"]) == vk
              and e.get("status") not in ("excluded", "fused_title")]
        em = [j for j, e in enumerate(en) if j not in used_en and e["label"] == label and en_key(e["text"]) in ens
              and e.get("status") not in ("excluded", "fused_title")]
        if not vm or not em:
            continue
        if len(vm) != len(em):  # a copy the NER of one side did not label
            side = "en" if len(vm) > len(em) else "vi"
            ents, txt, src = (en, rec["en_text"], "from_vi") if side == "en" else (vi, rec["vi_text"], "from_en")
            surfaces = {clean_en_span(ents[j]["text"]) if side == "en" else ents[j]["text"]
                        for j in (em if side == "en" else vm)}
            for name in sorted(surfaces, key=len, reverse=True):
                for ks, ke in _name_occurrences(txt, name, [(e["start"], e["end"]) for e in ents]):
                    new = {"start": ks, "end": ke, "text": name, "label": label, "score": 0.0, "source": src,
                           "reasons": [], "status": "unmatched", "links": [], "repeat": True}
                    if doc_span:
                        new["doc_start"], new["doc_end"] = doc_span(side, ks, ke)
                    ents.append(new)
                    (em if side == "en" else vm).append(len(ents) - 1)
            vm.sort(key=lambda i: vi[i]["start"])
            em.sort(key=lambda j: en[j]["start"])
        # when the counts differ, a VI copy that is part of a title ("Thủ tướng Chính phủ" = "Prime Minister") is the
        # likelier extra one. The old links say nothing here: both finders return the first occurrence, so the first
        # copies are "both" whichever they are. Where the EN covers only part of the bead, position can pick wrongly.
        vi_skip = [0.2 if _VI_TITLE_BEFORE_RE.search(_normalize_text(rec["vi_text"][:vi[i]["start"]])) else 0.5
                   for i in vm]
        matched = _monotone_match([vi[i]["start"] / vlen for i in vm], [en[j]["start"] / elen for j in em],
                                  vi_skip=vi_skip)
        group_links = {(vm[a], em[b]) for a, b in matched}
        vm_set, em_set = set(vm), set(em)
        matched_vi, matched_en = {i for i, _ in group_links}, {j for _, j in group_links}
        for (i, j) in old:  # within the group every old link is replaced; a matched copy also loses outside links
            if (i in vm_set and j in em_set) or i in matched_vi or j in matched_en:
                drop.add((i, j))
        for i, j in group_links:
            new_links[(i, j)] = old.get((i, j)) or {"vi": i, "en": j, "directions": [],
                                                    "status": ens[en_key(en[j]["text"])]}
        used_vi |= matched_vi
        used_en |= matched_en
    kept = {k: p for k, p in old.items() if k not in drop}
    kept.update(new_links)
    changed = len(set(kept) ^ set(old))
    if not changed:
        return 0
    # entities that existed only as the other side of a dropped link go away
    linked_vi, linked_en = {i for i, _ in kept}, {j for _, j in kept}
    keep_vi = [i for i, e in enumerate(vi) if e["source"] == "ner" or i in linked_vi]
    keep_en = [j for j, e in enumerate(en) if e["source"] == "ner" or j in linked_en]
    vmap, emap = {o: n for n, o in enumerate(keep_vi)}, {o: n for n, o in enumerate(keep_en)}
    vi[:] = [vi[i] for i in keep_vi]
    en[:] = [en[j] for j in keep_en]
    new_pairs = []
    for (i, j), p in sorted(kept.items()):
        q = {**p, "vi": vmap[i], "en": emap[j]}
        q["vi_text"], q["en_text"], q["label"] = vi[q["vi"]]["text"], clean_en_span(en[q["en"]]["text"]), vi[q["vi"]]["label"]
        new_pairs.append(q)
    pairs[:] = new_pairs
    for side, key in ((vi, "vi"), (en, "en")):
        for idx, ent in enumerate(side):
            mine = [p for p in pairs if p[key] == idx]
            ent["links"] = [p["en" if key == "vi" else "vi"] for p in mine]
            if mine:
                ent["status"] = min((p["status"] for p in mine), key=lambda s: _PAIR_RANK[s])
            elif ent.get("status") != "fused_title":
                ent["status"] = "unmatched"
    return changed


def summarize(records: Sequence[dict]) -> tuple[list[dict], Counter, Counter]:
    """Unique train pairs (by VI key, EN text, label) with counts, pair counts by status, entity counts."""
    pairs_agg: dict[tuple[str, str, str], dict] = {}
    status_counts: Counter = Counter()
    entity_counts: Counter = Counter()
    for r in records:
        for p in r["pairs"]:
            vi_e = r["vi_entities"][p["vi"]]
            if p.get("round_trip"):
                status_counts[(r["split"], p["label"], "round_trip:" + "+".join(p["round_trip"]))] += 1
            status_counts[(r["split"], p["label"], p["status"])] += 1
            if r["split"] == "train":
                key = (vi_key(vi_e["text"]), p["en_text"], p["label"])
                agg = pairs_agg.setdefault(key, {"vi": vi_e["text"], "en": p["en_text"], "label": p["label"],
                                                 "count": 0, "docs": set(), "status": Counter(),
                                                 "example": {"sample_id": r["sample_id"], "bead": r["bead"]}})
                agg["count"] += 1
                agg["docs"].add(r["sample_id"])
                agg["status"][p["status"]] += 1
        for side in ("vi", "en"):
            for e in r[f"{side}_entities"]:
                entity_counts[(r["split"], side, e["label"], e["source"], e["status"])] += 1
    unique = [{**a, "docs": len(a["docs"]), "status": dict(a["status"])}
              for a in sorted(pairs_agg.values(), key=lambda a: (a["label"], -a["count"], a["vi"]))]
    return unique, status_counts, entity_counts


# Pair statuses trusted as M-ETA references (team decision 17/12): en2vi-only pairs are left out, because the EN->VI
# finder often cuts the VI name short ("Luật Đất" for "Luật Đất đai"); the four kept groups hold ~93% of train pairs
# and scored 27-30/30 strict in the reviewed sample.
EAMT_REF_STATUSES = ("both", "vi2en", "relinked", "known_pair")


def eamt_records(records: Sequence[dict], splits: Sequence[str] = ("public_test",),
                 statuses: Sequence[str] = EAMT_REF_STATUSES) -> tuple[list[dict], Counter]:
    """VI->EN input for eamt_eval, one record per bead: src = the VI text, ref = the human EN text, and every VI
    entity with en_refs = the EN phrases of its pairs whose status is in `statuses`. An entity with no such pair keeps
    en_refs [] (EPR and DECR still count it, M-ETA skips it). Excluded and untranslated beads are left out. `hyp` is
    not set: eval_eamt.py takes the system output from --hyp-file, keyed by segment_id."""
    keep = set(statuses)
    out: list[dict] = []
    counts: Counter = Counter()
    for r in sorted(records, key=lambda r: (r["split"], r["sample_id"], r["bead"])):
        if r["split"] not in splits:
            continue
        if r.get("excluded") or r.get("en_untranslated"):
            counts["beads_skipped"] += 1
            continue
        refs: dict[int, list[str]] = {}
        pair_status: dict[int, list[str]] = {}
        for p in r["pairs"]:
            counts[f"pairs_{'kept' if p['status'] in keep else 'dropped'}:{p['status']}"] += 1
            if p["status"] in keep and p["en_text"] not in refs.setdefault(p["vi"], []):
                refs[p["vi"]].append(p["en_text"])
                pair_status.setdefault(p["vi"], []).append(p["status"])
        entities = []
        for k, e in enumerate(r["vi_entities"]):
            if r["vi_text"][e["start"]:e["end"]] != e["text"]:
                raise ValueError(f"{r['sample_id']}#{r['bead']}: entity {e['text']!r} is not at its offsets")
            entities.append({"start": e["start"], "end": e["end"], "label": e["label"], "text": e["text"],
                             "en_refs": refs.get(k, []), "pair_status": pair_status.get(k, [])})
            counts["entities"] += 1
            counts["entities_with_refs"] += bool(refs.get(k))
        if not entities:
            continue
        counts["segments"] += 1
        out.append({"segment_id": f"{r['sample_id']}#{r['bead']}", "doc_id": r["sample_id"], "split": r["split"],
                    "src": r["vi_text"], "ref": r["en_text"], "entities": entities})
    return out, counts


# ---------------------------------------------------------------- excluded passages (alignment_review.jsonl)

_MD_CHARS = set("*#`>|_\\")


def _normalized_with_map(text: str) -> tuple[str, list[int]]:
    """Text without whitespace and markdown symbols, plus each kept character's offset in `text`. The review file and
    the markdown differ in line breaks, indentation, bold marks and stray spaces ("NĐ- CP")."""
    offsets = [k for k, ch in enumerate(text) if not ch.isspace() and ch not in _MD_CHARS]
    return "".join(text[k] for k in offsets), offsets


def passage_ranges(document: str, passages: Sequence[str], probe: int = 200) -> list[tuple[int, int]]:
    """Character ranges of the passages in the document, compared without whitespace and markdown symbols; when the
    whole passage is not found, its first and last `probe` characters locate it."""
    norm_doc, offsets = _normalized_with_map(document)
    out = []
    for passage in passages:
        norm, _ = _normalized_with_map(passage)
        if not norm:
            continue
        k = norm_doc.find(norm)
        if k >= 0:
            out.append((offsets[k], offsets[k + len(norm) - 1] + 1))
            continue
        n = min(probe, max(40, len(norm) // 2))  # a short passage with a typo near its end still has a clean half
        lengths = [m for m in (n, 80, 40) if m <= n]
        k = next((x for x in (norm_doc.find(norm[:m]) for m in lengths) if x >= 0), -1)
        if k < 0:
            continue
        end = k + len(norm)
        for m in lengths:
            t = norm_doc.find(norm[-m:], k)
            if t >= 0 and t + m - k <= 2 * len(norm):
                end = t + m
                break
        out.append((offsets[k], offsets[min(end, len(norm_doc)) - 1] + 1))
    return out


def overlaps(start: int, end: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(start < e and s < end for s, e in ranges)


def collapsed_offsets(document: str, start: int, end: int) -> list[int]:
    """Document offset of each character of `re.sub(r"\\s+", " ", document[start:end]).strip()` (a bitext_align Unit's
    text), plus one entry for its end: NER runs on unit texts, labels are kept with document offsets too."""
    out: list[int] = []
    pos = start
    for m in re.finditer(r"\s+", document[start:end]):
        s, e = start + m.start(), start + m.end()
        out.extend(range(pos, s))
        if out and e < end:  # inner run -> one space; leading/trailing runs are stripped
            out.append(s)
        pos = e
    out.extend(range(pos, end))
    out.append(out[-1] + 1 if out else start)
    return out


def chunk_text(text: str, max_words: int = 300) -> list[tuple[int, str]]:
    """(offset, piece) windows of at most max_words words, so GLiNER (384 words) does not truncate a long unit."""
    words = list(re.finditer(r"\S+", text))
    if len(words) <= max_words:
        return [(0, text)]
    out = []
    for i in range(0, len(words), max_words):
        start, end = words[i].start(), words[min(i + max_words, len(words)) - 1].end()
        out.append((start, text[start:end]))
    return out


Embedder = Callable[[list[str]], "object"]
