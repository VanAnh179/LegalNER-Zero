"""Prepare Vietnamese NER segments from the VLSP train and public-test CSVs."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .structure import LEGAL_HEADING, parse


DEV_DOMAIN = "So_huu_tri_tue"
TEST_DOMAINS = {"Bat_dong_san", "Thu_tuc_to_tung"}


@dataclass(frozen=True)
class Document:
    sample_id: str
    domain: str
    text: str


def read_documents(path: Path, domains: set[str]) -> list[Document]:
    documents = []
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        required = {"sample_id", "category", "vietnamese_markdown", "english_markdown"}
        missing = required.difference(rows.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing VLSP CSV columns {', '.join(sorted(missing))}")

        for row in rows:
            domain = row["category"]
            if domain not in domains:
                continue
            sample_id = row["sample_id"]
            source_text = row["vietnamese_markdown"]
            if not sample_id or not source_text or not source_text.strip():
                raise ValueError(f"{path.name}: missing ID or Vietnamese text on row {rows.line_num}")
            if sample_id in seen_ids:
                raise ValueError(f"{path.name}: duplicate sample_id {sample_id}")
            seen_ids.add(sample_id)
            documents.append(Document(sample_id, domain, source_text))

    absent_domains = domains.difference(doc.domain for doc in documents)
    if absent_domains:
        raise ValueError(f"{path.name}: no data for {', '.join(sorted(absent_domains))}")
    return sorted(documents, key=lambda doc: doc.sample_id)


def deduplicate(documents: list[Document], seen_texts: set[bytes]) -> list[Document]:
    unique = []
    for doc in documents:
        normalized = " ".join(doc.text.split()).casefold()
        fingerprint = sha256(normalized.encode("utf-8")).digest()
        if fingerprint in seen_texts:
            continue
        seen_texts.add(fingerprint)
        unique.append(doc)
    return unique


def segment_rows(document: Document, split: str):
    section_id = "preamble"
    heading = ""
    for node in parse(document.text):
        if node.kind == "heading":
            section_id = node.id
            match = LEGAL_HEADING.match(node.raw)
            kind = (match["article"] or match["division"]).casefold() if match else ""
            heading = node.raw.strip() if kind in {"điều", "mục"} else ""
            continue
        if not node.translate:
            continue

        start = node.start + len(node.raw) - len(node.raw.lstrip())
        end = node.start + len(node.raw.rstrip())
        yield {
            "split": split,
            "sample_id": document.sample_id,
            "domain": document.domain,
            "segment_id": f"{document.sample_id}:{node.id}",
            "section_id": f"{document.sample_id}:{section_id}",
            "heading": heading,
            "kind": node.kind,
            "start": start,
            "end": end,
            "text": document.text[start:end],
        }


def prepare(train: Path, public_test: Path, output: Path):
    if len({train.resolve(), public_test.resolve(), output.resolve()}) != 3:
        raise ValueError("Train, public test and output must be distinct files.")

    csv.field_size_limit(10_000_000)
    seen_texts: set[bytes] = set()
    public = deduplicate(read_documents(public_test, TEST_DOMAINS), seen_texts)
    dev = deduplicate(read_documents(train, {DEV_DOMAIN}), seen_texts)
    if not dev or {doc.domain for doc in public} != TEST_DOMAINS:
        raise ValueError("At least one required domain has no distinct source documents.")

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with TemporaryDirectory(dir=output.parent) as temporary_directory:
        temporary = Path(temporary_directory) / output.name
        with temporary.open("w", encoding="utf-8", newline="\n") as destination:
            for split, documents in (("dev", dev), ("public_test", public)):
                for doc in documents:
                    for row in segment_rows(doc, split):
                        destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                        counts[split, doc.domain] += 1
        temporary.replace(output)

    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--public-test", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/vlsp_segments.jsonl"))
    args = parser.parse_args()

    try:
        counts = prepare(args.train, args.public_test, args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    for (split, domain), count in sorted(counts.items()):
        print(f"{split} / {domain}: {count} segments")
    print(args.output)


if __name__ == "__main__":
    main()
