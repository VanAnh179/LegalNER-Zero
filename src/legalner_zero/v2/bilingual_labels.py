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
_VI_TITLE_START_RE = re.compile(
    r"^(?:bộ trưởng|thứ trưởng|thủ tướng|phó|chủ tịch|giám đốc|tổng giám đốc|cục trưởng|tổng cục trưởng|"
    r"chi cục trưởng|vụ trưởng|chánh án|viện trưởng|chánh thanh tra|trưởng|thủ trưởng|người đứng đầu|"
    r"chủ nhiệm|tư lệnh|chỉ huy trưởng|đồn trưởng|đội trưởng|thẩm phán|kiểm sát viên|công chứng viên)\b"
)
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
