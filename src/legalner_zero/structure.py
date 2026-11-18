"""Lossless parsing adapted from the VLSP document_mt/structure.py module."""
from __future__ import annotations

from dataclasses import dataclass
import re

LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
LEGAL_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:\*\*|__)?"
    r"(?:(?P<article>Article|Điều)\s+\d+[a-z]?|"
    r"(?P<division>Chapter|Chương|Section|Mục)\s+(?:\d+[a-z]?|[IVXLCDM]+))\b",
    re.I,
)
MARKDOWN_HEADING = re.compile(r"^\s*#{1,6}\s+")
SCOPE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:PHỤ LỤC|APPENDIX|ANNEX|QUY CHẾ|REGULATIONS|QUY ĐỊNH|REGULATION)(?:\b|\s)", re.I)
SIGN = re.compile(r"^\s*(?:\(?signed\)?|\(?đã ký\)?|FOR THE\b|ON BEHALF OF\b|TM\.|KT\.|CHỦ TỊCH\b|THỦ TƯỚNG\b|PRESIDENT\b|PRIME MINISTER\b)", re.I)
LIST = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+|[a-zđ][.)]\s+)", re.I)
SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
ARTICLE = re.compile(r"\b(?:Article|Điều)\s+(\d+[a-z]?)\b", re.I)


@dataclass(frozen=True)
class Node:
    id: str
    start: int
    end: int
    raw: str
    kind: str
    scope: str
    path: tuple[str, ...] = ()
    context: str = ""

    @property
    def translate(self):
        return self.kind not in ("keep", "name") and bool(LETTER.search(self.raw))


def _cells(line):
    """Offsets of unescaped pipe cells; reject ambiguous escaped syntax."""
    if "\\|" in line or "|" not in line:
        return None
    end = len(line.rstrip("\r\n"))
    pipes = [m.start() for m in re.finditer(r"\|", line[:end])]
    lo, hi = 0, end
    if line[:pipes[0]].strip() == "":
        lo = pipes.pop(0) + 1
    if pipes and line[pipes[-1] + 1:end].strip() == "":
        hi = pipes.pop()
    cuts = [lo] + [p + 1 for p in pipes]
    stops = pipes + [hi]
    return list(zip(cuts, stops))


def parse(text: str) -> list[Node]:
    lines = text.splitlines(keepends=True)
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    nodes, scope, path, signature = [], "main", [], False
    pending = None

    def emit(a, b, kind, context=""):
        if b > a:
            nodes.append(Node(f"SEG_{len(nodes):06d}", a, b, text[a:b], kind, scope, tuple(path), context))

    def flush(stop):
        nonlocal pending
        if pending is not None:
            emit(pending, stop, "body")
            pending = None

    i = 0
    while i < len(lines):
        line, start = lines[i], starts[i]
        end = start + len(line)
        # Only treat a pipe block as a definite table when its schema is present.
        if i + 1 < len(lines) and "|" in line and SEPARATOR.match(lines[i + 1]):
            flush(start)
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                j += 1
            header = _cells(line)
            rows = [_cells(lines[k]) for k in range(i, j) if k != i + 1]
            definite = header and all(r and len(r) == len(header) for r in rows)
            if definite:
                labels = [line[a:b].strip() for a, b in header]
                for k in range(i, j):
                    base = starts[k]
                    if k == i + 1:
                        emit(base, base + len(lines[k]), "keep")
                        continue
                    cursor = 0
                    for ci, (a, b) in enumerate(_cells(lines[k])):
                        emit(base + cursor, base + a, "keep")
                        cell = lines[k][a:b]
                        emit(base + a, base + b, "table_cell" if LETTER.search(cell) else "keep",
                             f"Table columns: {' | '.join(labels)}\nColumn: {labels[ci]}\nRow: {lines[k].strip()}")
                        cursor = b
                    emit(base + cursor, base + len(lines[k]), "keep")
            else:
                for k in range(i, j):
                    emit(starts[k], starts[k] + len(lines[k]), "table_uncertain")
            i = j
            continue
        if not line.strip():
            flush(start)
            emit(start, end, "keep")
        elif SCOPE.match(line) or line.strip() in ('"', '“', '”', '```'):
            flush(start)
            scope = f"scope_{start}"
            path, signature = [], False
            emit(start, end, "heading")
            path = [line.strip()]
        elif LEGAL_HEADING.match(line) or MARKDOWN_HEADING.match(line):
            flush(start)
            label = line.strip()
            if ARTICLE.match(label.lstrip("# *_")):
                path = [p for p in path if not ARTICLE.match(p.lstrip("# *_"))] + [label]
            else:
                path = (path[:1] + [label])[-3:]
            signature = False
            emit(start, end, "heading")
        elif SIGN.match(line):
            flush(start)
            signature = True
            emit(start, end, "signature")
        elif signature and len(line.split()) <= 6 and all(w[:1].isupper() for w in line.strip().split()):
            flush(start)
            emit(start, end, "name")
            signature = False
        elif "|" in line:
            flush(start)
            emit(start, end, "table_uncertain")
        elif LIST.match(line):
            flush(start)
            emit(start, end, "list")
        else:
            signature = False
            if pending is None:
                pending = start
        i += 1
    flush(len(text))
    assert "".join(n.raw for n in nodes) == text
    assert all(n.raw == text[n.start:n.end] for n in nodes)
    return nodes
