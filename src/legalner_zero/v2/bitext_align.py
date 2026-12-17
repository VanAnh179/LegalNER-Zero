"""Sentence alignment of a VLSP VI document with its human EN translation, and lookup of the EN text for a VI span.

VLSP pairs are aligned only at document level, and line counts differ (hard wraps, merged or split lines), so the
unit is the sentence: hard-wrapped lines are joined, paragraphs split at blank lines and list markers, and a
paragraph split after . ! ? ; when the next word starts with a capital or a digit. Every VI unit keeps its character
offsets in the document, so a silver span can be mapped to its unit.

Alignment follows Vecalign (Thompson and Koehn, 2019) in a simplified form: dynamic programming over sentence
embeddings (LaBSE), beads 1-1, 1-2, 2-1, 1-0, 0-1, cost 1 - cosine, a fixed cost for skipping a sentence, and a band
around the diagonal. A merged pair of sentences is represented by the normalized sum of their embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:  # numpy is only needed for alignment, not for splitting
    import numpy as np

Embedder = Callable[[list[str]], "np.ndarray"]

_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n")
_LIST_START_RE = re.compile(
    r"^[ \t]*(?:[a-zđ]\)|\d+(?:\.\d+)*[.)]|[-–•+*]\s|điều\s+\d|article\s+\d|chương\s|chapter\s|mục\s+\d|section\s+\d)",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?;](?=\s+)")
_MARKER_ONLY_RE = re.compile(
    r"\s*(?:\d+(?:\.\d+)*|[a-zđ]|[IVXLC]+|(?:điều|article|chương|chapter|mục|section|phần|part)\s+[\dIVXLC]+\w*)",
    re.IGNORECASE,
)
_NO_SPLIT_BEFORE_RE = re.compile(r"(?:\b(?:no|nos|art|arts|dr|mr|mrs|ms|st|vs|etc|e\.g|i\.e|tp|tr)|\b[A-ZĐ])$", re.I)


@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    text: str  # whitespace collapsed


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _blocks(document: str) -> list[tuple[int, int]]:
    """Paragraphs separated by blank lines; a line starting with a list marker also starts a block."""
    blocks: list[tuple[int, int]] = []
    start = 0
    for match in list(_PARAGRAPH_BREAK_RE.finditer(document)) + [None]:
        end = match.start() if match else len(document)
        piece_start = start
        offset = start
        for line in document[start:end].split("\n"):
            if offset > piece_start and _LIST_START_RE.match(line):
                blocks.append((piece_start, offset - 1))
                piece_start = offset
            offset += len(line) + 1
        blocks.append((piece_start, end))
        if match:
            start = match.end()
    return [(s, e) for s, e in blocks if document[s:e].strip()]


def split_units(document: str) -> list[Unit]:
    units: list[Unit] = []
    for b_start, b_end in _blocks(document):
        cut = b_start
        for match in _SENTENCE_END_RE.finditer(document, b_start, b_end):
            after = document[match.end() : b_end].lstrip()
            if not after or not (after[0].isupper() or after[0].isdigit() or after[0] in "“\"(«"):
                continue
            if _NO_SPLIT_BEFORE_RE.search(document[max(b_start, match.start() - 6) : match.start()]):
                continue
            if _MARKER_ONLY_RE.fullmatch(document[cut : match.start()]):
                continue  # "2." or "Điều 3." stays with the text it introduces
            units.append((cut, match.end()))
            cut = match.end()
        units.append((cut, b_end))
    out = []
    for s, e in units:
        text = _collapse(document[s:e])
        if text:
            lead = len(document[s:e]) - len(document[s:e].lstrip())
            out.append(Unit(s + lead, e, text))
    return out


@dataclass(frozen=True)
class Bead:
    vi: tuple[int, ...]
    en: tuple[int, ...]
    score: float  # cosine of the bead; 0 for a skipped sentence


_BEADS = ((1, 1), (1, 2), (2, 1), (1, 0), (0, 1))


def _dp(s11, s12, s21, n, m, width, skip_cost, merge_penalty, cost, back):  # pragma: no cover - jitted when possible
    """Fill cost/back. s12[i-1, j-1] = vi[i-1] . (en[j-2] + en[j-1]); s21[i-1, j-1] = (vi[i-2] + vi[i-1]) . en[j-1]."""
    cost[0, 0] = 0.0
    for i in range(n + 1):
        centre = (i * m + n // 2) // n
        lo = max(0, centre - width)
        hi = min(m, centre + width)
        for j in range(lo, hi + 1):
            if i == 0 and j == 0:
                continue
            best = 1e18
            arg = -1
            if i >= 1 and j >= 1 and cost[i - 1, j - 1] < 1e17:
                v = cost[i - 1, j - 1] + 1.0 - s11[i - 1, j - 1]
                if v < best:
                    best, arg = v, 0
            if i >= 1 and j >= 2 and cost[i - 1, j - 2] < 1e17:
                v = cost[i - 1, j - 2] + 1.0 - s12[i - 1, j - 1] + merge_penalty
                if v < best:
                    best, arg = v, 1
            if i >= 2 and j >= 1 and cost[i - 2, j - 1] < 1e17:
                v = cost[i - 2, j - 1] + 1.0 - s21[i - 1, j - 1] + merge_penalty
                if v < best:
                    best, arg = v, 2
            if i >= 1 and cost[i - 1, j] < 1e17:
                v = cost[i - 1, j] + skip_cost
                if v < best:
                    best, arg = v, 3
            if j >= 1 and cost[i, j - 1] < 1e17:
                v = cost[i, j - 1] + skip_cost
                if v < best:
                    best, arg = v, 4
            cost[i, j] = best
            back[i, j] = arg


try:  # numba makes long documents (thousands of sentences) take seconds instead of minutes
    from numba import njit

    _dp_fast = njit(cache=True)(_dp)
except ImportError:  # pragma: no cover - depends on the environment
    _dp_fast = _dp


def _pair_sums(emb):
    import numpy as np

    merged = np.zeros_like(emb)
    if len(emb) > 1:
        merged[1:] = emb[:-1] + emb[1:]
        norms = np.linalg.norm(merged[1:], axis=1, keepdims=True)
        merged[1:] /= np.where(norms == 0, 1.0, norms)
    return merged


def align(
    vi_emb,
    en_emb,
    *,
    skip_cost: float = 0.6,
    merge_penalty: float = 0.03,
    band: int | None = None,
) -> list[Bead]:
    """Monotonic alignment of two sequences of L2-normalized sentence embeddings."""
    import numpy as np

    n, m = len(vi_emb), len(en_emb)
    if n == 0 or m == 0:
        return [Bead((i,), (), 0.0) for i in range(n)] + [Bead((), (j,), 0.0) for j in range(m)]
    width = band if band is not None else max(40, int(0.12 * max(n, m)) + abs(n - m))
    vi_emb = np.asarray(vi_emb, dtype=np.float32)
    en_emb = np.asarray(en_emb, dtype=np.float32)
    vi_pair, en_pair = _pair_sums(vi_emb), _pair_sums(en_emb)
    s11 = vi_emb @ en_emb.T
    s12 = vi_emb @ en_pair.T
    s21 = vi_pair @ en_emb.T
    cost = np.full((n + 1, m + 1), 1e18)
    back = np.full((n + 1, m + 1), -1, dtype=np.int8)
    _dp_fast(s11, s12, s21, n, m, width, float(skip_cost), float(merge_penalty), cost, back)
    if cost[n, m] >= 1e17:
        raise ValueError("alignment band too narrow")
    beads: list[Bead] = []
    i, j = n, m
    while i or j:
        di, dj = _BEADS[back[i, j]]
        vi_idx = tuple(range(i - di, i))
        en_idx = tuple(range(j - dj, j))
        if di and dj:
            v = vi_emb[i - 1] if di == 1 else vi_pair[i - 1]
            e = en_emb[j - 1] if dj == 1 else en_pair[j - 1]
            score = float(v @ e)
        else:
            score = 0.0
        beads.append(Bead(vi_idx, en_idx, score))
        i, j = i - di, j - dj
    return beads[::-1]


@dataclass
class AlignedDocument:
    vi_units: list[Unit]
    en_units: list[Unit]
    beads: list[Bead]

    def __post_init__(self) -> None:
        self._bead_of_vi = {i: b for b in self.beads for i in b.vi}
        self._starts = [u.start for u in self.vi_units]

    def vi_unit_at(self, offset: int) -> int | None:
        import bisect

        k = bisect.bisect_right(self._starts, offset) - 1
        if k >= 0 and self.vi_units[k].start <= offset < self.vi_units[k].end:
            return k
        return None

    def en_for_span(self, start: int, end: int) -> tuple[str, float, tuple[int, ...]] | None:
        """EN text aligned to the VI unit(s) that hold [start, end), its bead score and the VI unit indices."""
        first, last = self.vi_unit_at(start), self.vi_unit_at(max(start, end - 1))
        if first is None or last is None:
            return None
        vi_idx = range(first, last + 1)
        beads = []
        for i in vi_idx:
            bead = self._bead_of_vi.get(i)
            if bead is not None and bead not in beads:
                beads.append(bead)
        en_idx = tuple(j for b in beads for j in b.en)
        if not en_idx:
            return None
        text = " ".join(self.en_units[j].text for j in en_idx)
        return text, min(b.score for b in beads), tuple(vi_idx)


def align_document(vi_doc: str, en_doc: str, embed: Embedder) -> AlignedDocument:
    import numpy as np

    vi_units, en_units = split_units(vi_doc), split_units(en_doc)
    vi_emb = embed([u.text for u in vi_units]) if vi_units else np.zeros((0, 1))
    en_emb = embed([u.text for u in en_units]) if en_units else np.zeros((0, 1))
    return AlignedDocument(vi_units, en_units, align(vi_emb, en_emb))


def alignment_stats(beads: Sequence[Bead]) -> dict:
    kinds: dict[str, int] = {}
    for b in beads:
        key = f"{len(b.vi)}-{len(b.en)}"
        kinds[key] = kinds.get(key, 0) + 1
    scores = [b.score for b in beads if b.vi and b.en]
    return {"beads": len(beads), "kinds": kinds, "mean_score": sum(scores) / len(scores) if scores else None}
