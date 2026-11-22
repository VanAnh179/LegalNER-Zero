"""Build the target window for paired NER inference."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
import re

from .structure import LEGAL_HEADING


SENTENCE_END = re.compile(r"(?P<mark>[.!?…]+)[\"'”’»\)\]]*(?=\s|$)")
LIST_NUMBER = re.compile(r"(?:\d+|[a-zđ])", re.I)
ABBREVIATION = re.compile(r"\b(?:TP|TS|ThS|GS|PGS|BS|No|v\.v|(?-i:[A-ZĐ]))$", re.I)
CONTEXT_KINDS = {"body", "list"}


@dataclass(frozen=True)
class Neighbor:
    segment_id: str
    text: str


@dataclass(frozen=True)
class Case:
    segment_id: str
    section_id: str
    text: str
    heading: str = ""
    before: Neighbor | None = None
    after: Neighbor | None = None

    def model_input(self, mode: str) -> tuple[str, int]:
        if mode == "A":
            return self.text, 0
        prefix = "\n\n".join(part for part in (self.heading, self.before.text if self.before else "") if part)
        if prefix:
            prefix += "\n\n"
        suffix = f"\n\n{self.after.text}" if self.after else ""
        return prefix + self.text + suffix, len(prefix)


def edge_sentence(text: str, *, first: bool) -> str:
    """Take one complete sentence at the near edge, or skip an open ending."""
    start = 0
    last = ""
    for end in SENTENCE_END.finditer(text):
        body = text[start:end.start()].strip()
        if not body:
            continue
        if end["mark"] == ".":
            if LIST_NUMBER.fullmatch(body):
                continue
            if text[end.end():].strip() and ABBREVIATION.search(body):
                continue
        last = text[start:end.end()].strip()
        if first:
            return last
        start = end.end()
    return last if not text[start:].strip() else ""


def section_title(row: dict, heading_ends: dict[str, int]) -> str:
    heading = row["heading"].strip()
    length = heading_ends.get(row["section_id"], len(heading))
    if heading and not 0 < length <= len(heading):
        raise ValueError(f"Invalid title boundary for {row['section_id']}")
    title = heading[:length].split("\n", 1)[0].strip()
    match = LEGAL_HEADING.match(title)
    if match and title.lstrip("#* _").casefold().startswith(("điều", "mục")):
        return title
    return ""


def section_neighbor(target: dict, neighbor: dict, *, first: bool) -> Neighbor | None:
    if (
        target["section_id"] != neighbor["section_id"]
        or neighbor["kind"] not in CONTEXT_KINDS
        or target["heading"] != neighbor["heading"]
    ):
        return None
    sentence = edge_sentence(neighbor["text"], first=first)
    return Neighbor(neighbor["segment_id"], sentence) if sentence else None


def build_cases(source: list[dict], targets: list[dict], heading_ends: dict[str, int]) -> list[Case]:
    documents = defaultdict(list)
    for row in source:
        key = row["split"], row["domain"], row["sample_id"]
        if not row["text"].strip() or row["end"] - row["start"] != len(row["text"]) or row["start"] < 0:
            raise ValueError(f"Invalid source text or document offsets for {row['segment_id']}")
        documents[key].append(row)

    by_id = {}
    for document in documents.values():
        document.sort(key=lambda row: row["start"])
        for index, row in enumerate(document):
            segment_id = row["segment_id"]
            if segment_id in by_id:
                raise ValueError(f"Repeated source segment_id: {segment_id}")
            if index and document[index - 1]["end"] > row["start"]:
                raise ValueError(f"Overlapping source segments at {segment_id}")
            by_id[segment_id] = document, index

    cases = []
    seen = set()
    fields = ("text", "start", "end", "split", "domain", "sample_id", "section_id", "heading", "kind")
    for target in targets:
        segment_id = target["segment_id"]
        if segment_id in seen or segment_id not in by_id:
            raise ValueError(f"Repeated or unknown target segment_id: {segment_id}")
        seen.add(segment_id)
        document, index = by_id[segment_id]
        row = document[index]
        if any(field in target and target[field] != row[field] for field in fields):
            raise ValueError(f"Target differs from source for {segment_id}")

        heading = section_title(row, heading_ends)
        before = after = None
        if heading and row["kind"] in CONTEXT_KINDS:
            if index > 0:
                before = section_neighbor(row, document[index - 1], first=False)
            if index + 1 < len(document):
                after = section_neighbor(row, document[index + 1], first=True)
        cases.append(Case(segment_id, row["section_id"], row["text"], heading, before, after))
    if not cases:
        raise ValueError("No target segments")
    return cases


def project_entities(raw, model_text: str, target: str, offset: int, labels: dict[str, str]):
    stop = offset + len(target)
    if not 0 <= offset <= stop <= len(model_text) or model_text[offset:stop] != target:
        raise ValueError("Target window does not reproduce the original text")
    kept, rejected = [], []
    for entity in raw:
        start, end = entity["start"], entity["end"]
        label, surface, score = entity["label"], entity["text"], float(entity["score"])
        if (
            type(start) is not int or type(end) is not int or not 0 <= start < end <= len(model_text)
            or model_text[start:end] != surface or label not in labels or not isfinite(score) or not 0 <= score <= 1
        ):
            raise ValueError(f"Invalid model prediction: {entity!r}")
        result = {"start": start, "end": end, "text": surface, "label": labels[label], "score": score}
        if start < offset or end > stop:
            reason = "context_only" if end <= offset or start >= stop else "crosses_target_boundary"
            rejected.append({**result, "reason": reason})
            continue
        kept.append({**result, "start": start - offset, "end": end - offset})
    kept.sort(key=lambda entity: (entity["start"], entity["end"], entity["label"]))
    return kept, rejected
