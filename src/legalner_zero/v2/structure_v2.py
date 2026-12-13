"""Structure parser v2 fixing signature heading bleed, attached-plan scopes, and merged headings."""

from __future__ import annotations

import re

from ..structure import (
    ARTICLE,
    LEGAL_HEADING,
    LETTER,
    LIST,
    MARKDOWN_HEADING,
    SCOPE,
    SEPARATOR,
    SIGN,
    Node,
    _cells,
)

# Standalone uppercase/markdown headings that introduce attached plans, programs, or lists.
ATTACHED_DOC_SCOPE = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:\*\*|__)?"
    r"(?:KẾ\s+HOẠCH|CHƯƠNG\s+TRÌNH|ĐỀ\s+ÁN|DANH\s+MỤC)\b"
    r"(?![^.\n]{0,40}\b(?:này|sau\s+đây)\b)",
)

# Roman-numeral section headings inside attached plans/appendices (e.g., "I. MỤC ĐÍCH", "**II. NỘI DUNG**").
ROMAN_SECTION_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:\*\*|__)?[IVXLCDM]+\.\s+"
    r"[A-ZĐÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]"
)

# Markers inside a heading line where body prose was accidentally glued onto the title.
GLUED_CLAUSE_SPLIT = re.compile(r"\s+(?=(?:\d+\.\s+|[a-zđ]\)\s+))")
HEADING_SENTENCE_END = re.compile(r"[.!?…](?=\s+[A-ZĐÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ])")


def _is_attached_plan_heading(line: str) -> bool:
    stripped = line.strip().lstrip("#* _").rstrip("*_ ")
    if not stripped or not ATTACHED_DOC_SCOPE.match(line):
        return False
    # Treat as a new document scope only when written as a title (mostly uppercase or short heading line),
    # avoiding body sentences like "Kế hoạch sử dụng đất được phê duyệt..."
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if not alpha_chars:
        return False
    upper_ratio = sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)
    return upper_ratio >= 0.75 or MARKDOWN_HEADING.match(line) is not None


def extract_clean_heading(heading: str, max_chars: int = 140) -> str:
    """Trim glued body clauses from an Article/Section heading without manual overrides."""
    if not heading or not heading.strip():
        return ""
    first_line = heading.strip().split("\n", 1)[0].strip()
    if not first_line:
        return ""

    is_legal = bool(
        LEGAL_HEADING.match(first_line)
        or ROMAN_SECTION_HEADING.match(first_line)
        or _is_attached_plan_heading(first_line)
        or SCOPE.match(first_line)
    )
    if not is_legal:
        return ""

    # Preserve the leading "Điều N." / "Mục N." / "I." prefix before looking for glued numbered clauses.
    prefix_match = re.match(
        r"^\s*(?:#{1,6}\s+)?(?:\*\*|__)?(?:(?:Điều|Article|Mục|Section|Chương|Chapter)\s+(?:\d+[a-z]?|[IVXLCDM]+)|[IVXLCDM]+)\s*[.:]?\s*",
        first_line,
        re.IGNORECASE,
    )
    search_start = prefix_match.end() if prefix_match else 0

    clause_split = GLUED_CLAUSE_SPLIT.search(first_line, pos=search_start)
    if clause_split and clause_split.start() > search_start:
        first_line = first_line[: clause_split.start()].rstrip(" ,;:-")

    if len(first_line) > max_chars:
        sent_match = HEADING_SENTENCE_END.search(first_line, pos=search_start)
        if sent_match and sent_match.end() <= max_chars + 20:
            first_line = first_line[: sent_match.end()].strip()
        else:
            cut = first_line[:max_chars].rsplit(" ", 1)[0].strip()
            first_line = cut or first_line[:max_chars].strip()

    return first_line


def parse_v2(text: str) -> list[Node]:
    """Lossless document structure parser fixing signature bleed and attached-plan scopes."""
    lines = text.splitlines(keepends=True)
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    nodes: list[Node] = []
    scope, path, signature = "main", [], False
    pending: int | None = None

    def emit(a: int, b: int, kind: str, context: str = "", *, clear_path: bool = False) -> None:
        if b > a:
            node_path = () if clear_path else tuple(path)
            nodes.append(Node(f"SEG_{len(nodes):06d}", a, b, text[a:b], kind, scope, node_path, context))

    def flush(stop: int) -> None:
        nonlocal pending
        if pending is not None:
            emit(pending, stop, "body")
            pending = None

    i = 0
    while i < len(lines):
        line, start = lines[i], starts[i]
        end = start + len(line)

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
                        emit(
                            base + a,
                            base + b,
                            "table_cell" if LETTER.search(cell) else "keep",
                            f"Table columns: {' | '.join(labels)}\nColumn: {labels[ci]}\nRow: {lines[k].strip()}",
                        )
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
        elif SCOPE.match(line) or _is_attached_plan_heading(line) or line.strip() in ('"', "“", "”", "```"):
            flush(start)
            scope = f"scope_{start}"
            path, signature = [], False
            emit(start, end, "heading")
            path = [line.strip()]
        elif LEGAL_HEADING.match(line) or MARKDOWN_HEADING.match(line) or ROMAN_SECTION_HEADING.match(line):
            flush(start)
            label = line.strip()
            if ARTICLE.match(label.lstrip("# *_")):
                path = [p for p in path if not ARTICLE.match(p.lstrip("# *_"))] + [label]
            elif ROMAN_SECTION_HEADING.match(line):
                path = [p for p in path if not ROMAN_SECTION_HEADING.match(p)] + [label]
            else:
                path = (path[:1] + [label])[-3:]
            signature = False
            emit(start, end, "heading")
        elif SIGN.match(line):
            flush(start)
            signature = True
            # Signature lines never belong to a preceding Article/Section heading.
            emit(start, end, "signature", clear_path=True)
        elif signature and len(line.split()) <= 6 and all(w[:1].isupper() for w in line.strip().split()):
            flush(start)
            emit(start, end, "name", clear_path=True)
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
    assert all(n.raw == text[n.start : n.end] for n in nodes)
    return nodes


def segment_document_v2(text: str, sample_id: str, domain: str, split: str) -> list[dict]:
    """Segment a legal document using parse_v2, returning lossless segment dicts with clean headings."""
    rows: list[dict] = []
    section_id = "preamble"
    raw_heading = ""
    clean_heading = ""
    heading_scope = "main"

    for node in parse_v2(text):
        if node.kind == "heading":
            section_id = node.id
            heading_scope = node.scope
            raw_heading = node.raw.strip()
            clean_heading = extract_clean_heading(raw_heading)
            continue
        if not node.translate:
            continue

        # Signatures or segments that crossed into a new scope without a legal heading stay heading-free.
        if node.kind in ("signature", "name") or node.scope != heading_scope:
            effective_section = f"{sample_id}:unheaded_{node.scope}"
            effective_heading = ""
            effective_raw = ""
        else:
            effective_section = f"{sample_id}:{section_id}"
            effective_heading = clean_heading
            effective_raw = raw_heading

        start = node.start + len(node.raw) - len(node.raw.lstrip())
        end = node.start + len(node.raw.rstrip())
        rows.append(
            {
                "split": split,
                "sample_id": sample_id,
                "domain": domain,
                "segment_id": f"{sample_id}:{node.id}",
                "section_id": effective_section,
                "heading": effective_heading,
                "raw_heading": effective_raw,
                "kind": node.kind,
                "scope": node.scope,
                "start": start,
                "end": end,
                "text": text[start:end],
            }
        )
    return rows
