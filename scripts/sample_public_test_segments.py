"""Draw and lock the 120-segment public-test sample (task T12).

Reads the processed public-test segments and draws 60 segments from Bat_dong_san
(5 documents) and 60 from Thu_tuc_to_tung (4 documents), spread over the
documents, without filtering on length, kind or entity cues, so segments with
no entities or little context stay in. Marks 15 segments per domain for
independent double annotation.

Duplicate review (normalized text, whitespace and case folded):
  * pool segments that are near-duplicates of a dev segment are not eligible;
  * pool segments over the model's token limit (OVER_TOKEN_LIMIT) are not eligible;
  * no two selected segments are near-duplicates of each other.
"Near-duplicate" means a SequenceMatcher ratio of at least NEAR_DUP.

Outputs (default: data/annotations/):
  test_sample_120.jsonl         original segment fields + `double_annotate`
                                (this is what annotators open; no sampling hints)
  test_sample_120_sampling.csv  regex cues and double flag per segment (sampling
                                log, kept apart so annotators are not primed)

An existing output file is never replaced by different content unless
--overwrite is given, so the locked sample cannot drift by accident.

Standard library only. The regex cues (used for the double-annotation draw and the
sampling log, never for the main draw) are the patterns of sample_dev_segments.py,
so editing those patterns changes the double-annotation flags. Re-running with the
same input and seed gives the same sample.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sample_dev_segments as dev_cues  # noqa: E402

# sample_dev_segments.CAP = "[A-ZÀ-ỸĐ]" also matches lowercase Vietnamese letters (e.g. "đ", "à"),
# so "Tòa án đã" counts as an agency cue there. The cues below use the same patterns with
# capital letters only; sample_dev_segments.py itself is left as it was used for the dev sample.
UPPER = "[A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"


def _capitals_only(pattern: re.Pattern) -> re.Pattern:
    return re.compile(pattern.pattern.replace(dev_cues.CAP, UPPER), pattern.flags)


VAN_BAN_CUE = _capitals_only(dev_cues.VAN_BAN_CUE)
VAN_BAN_ALLCAPS = _capitals_only(dev_cues.VAN_BAN_ALLCAPS)
CO_QUAN_CUE = _capitals_only(dev_cues.CO_QUAN_CUE)


def cues(text: str) -> dict:
    """Regex hints that a segment may hold an entity (same strata as sample_dev_segments.cues)."""
    vb = bool(VAN_BAN_CUE.search(text) or VAN_BAN_ALLCAPS.search(text) or dev_cues.VAN_BAN_UNNUMBERED.search(text))
    cq = bool(CO_QUAN_CUE.search(text))
    trap = bool(dev_cues.TRAP.search(text))
    if vb and cq:
        stratum = "entity_both"
    elif vb:
        stratum = "entity_van_ban"
    elif cq:
        stratum = "entity_co_quan"
    elif trap:
        stratum = "hard_negative"
    else:
        stratum = "plain_negative"
    return {"van_ban_cue": vb, "co_quan_cue": cq, "trap_phrase": trap, "stratum": stratum}


SEED = 20261124
DOMAIN_DOCS = {"Bat_dong_san": 5, "Thu_tuc_to_tung": 4}
DOMAIN_TOTAL = 60  # segments per domain
DOUBLE_TOTAL = 15  # double-annotated segments per domain (25%)
DOC_FLOOR = 8  # minimum segments per document, as in the dev sample
DOUBLE_DOC_FLOOR = 2
NEAR_DUP = 0.9
# Double annotation only uses segments an annotator can judge in isolation.
DOUBLE_MIN_CHARS, DOUBLE_MAX_CHARS = 30, 800
# Share of each document's double-annotated segments drawn from segments with regex cues.
DOUBLE_CUE_SHARE = 0.5


# Segments whose Otter input exceeds the checkpoint limit of 1024 tokens in configuration A or B
# (Kaggle count, task T12: whoisjones/otter-cross-mmbert@8729188e, config and context code of T09).
# The A/B runner stops on such an input, so they cannot be scored and are not eligible.
#   A over the limit: 143:SEG_000020, 143:SEG_000028, 155:SEG_000048, 155:SEG_000056 (number tables)
#   B only:           143:SEG_000018 (34 characters; its next-sentence context is a table block), 155:SEG_000052
OVER_TOKEN_LIMIT = {
    "Bat_dong_san/143:SEG_000018",
    "Bat_dong_san/143:SEG_000020",
    "Bat_dong_san/143:SEG_000028",
    "Bat_dong_san/155:SEG_000048",
    "Bat_dong_san/155:SEG_000052",
    "Bat_dong_san/155:SEG_000056",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def similar(a: str, b: str) -> bool:
    """Near-duplicate test on already normalized strings."""
    if a == b:
        return True
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    return (
        matcher.real_quick_ratio() >= NEAR_DUP
        and matcher.quick_ratio() >= NEAR_DUP
        and matcher.ratio() >= NEAR_DUP
    )


def allocate(sizes: dict[str, int], total: int, floor: int) -> dict[str, int]:
    """Proportional allocation (largest remainder); documents below `floor` are raised to it.

    The extra segments for small documents come out of the shares of the others.
    """
    quota: dict[str, int] = {}
    free = dict(sizes)
    remaining = total
    while free:
        weight = sum(free.values())
        share = {doc: remaining * size // weight for doc, size in free.items()}
        leftovers = sorted(free, key=lambda d: (-(remaining * free[d] % weight), d))
        for doc in leftovers[: remaining - sum(share.values())]:
            share[doc] += 1
        low = [doc for doc in free if share[doc] < floor]
        if not low:
            quota.update(share)
            break
        for doc in low:
            quota[doc] = floor
            remaining -= floor
            del free[doc]
    if sum(quota.values()) != total or any(quota[d] > sizes[d] for d in quota):
        raise ValueError(f"Cannot allocate {total} segments over {sizes}")
    return quota


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_pool(path: Path) -> list[dict]:
    rows = load_jsonl(path)
    docs: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["split"] != "public_test" or row["domain"] not in DOMAIN_DOCS:
            raise ValueError(f"Unexpected split or domain: {row['segment_id']}")
        docs[row["domain"]].add(row["sample_id"])
    if {d: len(s) for d, s in docs.items()} != DOMAIN_DOCS:
        raise ValueError(f"Expected documents per domain {DOMAIN_DOCS}, found { {d: len(s) for d, s in docs.items()} }")
    if len({row["segment_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate segment_id in the public-test input")
    return rows


def first_match(queries: list[str], refs: list[str]) -> list[int | None]:
    """Index of the first ref that is a near-duplicate of each query (None if there is none).

    Same decision as `similar(query, ref)`; the reference string is analysed once and reused.
    """
    found: list[int | None] = [None] * len(queries)
    matcher = SequenceMatcher(None, "", "", autojunk=False)
    for j, ref in enumerate(refs):
        matcher.set_seq2(ref)
        for i, query in enumerate(queries):
            if found[i] is not None:
                continue
            if query == ref:
                found[i] = j
                continue
            matcher.set_seq1(query)
            if (
                matcher.real_quick_ratio() >= NEAR_DUP
                and matcher.quick_ratio() >= NEAR_DUP
                and matcher.ratio() >= NEAR_DUP
            ):
                found[i] = j
    return found


def dev_overlap(pool: list[dict], dev_rows: list[dict]) -> dict[str, str]:
    """segment_id -> dev segment_id for every pool segment that is a near-duplicate of a dev segment."""
    hits = first_match([normalize(r["text"]) for r in pool], [normalize(r["text"]) for r in dev_rows])
    return {row["segment_id"]: dev_rows[j]["segment_id"] for row, j in zip(pool, hits) if j is not None}


def draw_document(candidates: list[dict], n: int, rng: random.Random, kept: list[str]) -> list[dict]:
    """Pick n segments, favouring sections not yet represented, skipping near-duplicates.

    `kept` holds the normalized text of every segment selected so far (all domains).
    """
    pool = sorted(candidates, key=lambda r: r["segment_id"])
    rng.shuffle(pool)
    per_section: Counter = Counter()
    out: list[dict] = []
    while len(out) < n and pool:
        pool.sort(key=lambda r: per_section[r["section_id"]])  # stable: keeps shuffled order inside ties
        row = pool.pop(0)
        text = normalize(row["text"])
        if any(similar(text, other) for other in kept):
            continue
        out.append(row)
        kept.append(text)
        per_section[row["section_id"]] += 1
    if len(out) < n:
        raise RuntimeError(f"Only {len(out)} of {n} segments available in {candidates[0]['sample_id']}")
    return out


def has_cue(row: dict) -> bool:
    return row["van_ban_cue"] or row["co_quan_cue"]


def choose_double(sample: list[dict], seed: int) -> set[str]:
    """Mark DOUBLE_TOTAL segments per domain, spread over the documents.

    About half of each document's share comes from segments with regex cues, so
    the agreement check sees entities; the rest comes from segments without cues.
    Each document uses its own random stream, as in the main draw.
    """
    chosen: set[str] = set()
    for domain in DOMAIN_DOCS:
        in_domain = [r for r in sample if r["domain"] == domain]
        sizes = Counter(r["sample_id"] for r in in_domain)
        quota = allocate(dict(sizes), DOUBLE_TOTAL, DOUBLE_DOC_FLOOR)
        for doc in sorted(quota):
            usable = sorted(
                (r for r in in_domain
                 if r["sample_id"] == doc and r["kind"] != "signature"
                 and DOUBLE_MIN_CHARS <= len(r["text"]) <= DOUBLE_MAX_CHARS),
                key=lambda r: r["segment_id"],
            )
            pos = [r for r in usable if has_cue(r)]
            neg = [r for r in usable if not has_cue(r)]
            n_pos = min(len(pos), round(quota[doc] * DOUBLE_CUE_SHARE))
            n_pos = max(n_pos, quota[doc] - len(neg))  # negatives ran short: take more cue segments
            if n_pos > len(pos) or quota[doc] - n_pos > len(neg):
                raise RuntimeError(f"Not enough usable segments for double annotation in {doc}")
            rng = random.Random(f"{seed}:double:{doc}")
            picked = rng.sample(pos, n_pos) + rng.sample(neg, quota[doc] - n_pos)
            chosen |= {r["segment_id"] for r in picked}
    return chosen


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate(sample: list[dict], double: set[str], pool: list[dict], dev_rows: list[dict], quota: dict[str, int]) -> None:
    src = {r["segment_id"]: r for r in pool}
    ids = [r["segment_id"] for r in sample]
    require(len(ids) == DOMAIN_TOTAL * len(DOMAIN_DOCS) and len(set(ids)) == len(ids), "sample size or repeated ids")
    require(set(ids) <= src.keys(), "id outside the public-test pool")
    require(Counter(r["domain"] for r in sample) == {d: DOMAIN_TOTAL for d in DOMAIN_DOCS}, "per-domain count")
    require(Counter(r["sample_id"] for r in sample) == quota, "per-document count")
    for r in sample:
        s = src[r["segment_id"]]
        require(all(r[k] == s[k] for k in s), f"{r['segment_id']}: fields differ from the source")
    require(not OVER_TOKEN_LIMIT & set(ids), "sample contains a segment over the token limit")
    require(double <= set(ids), "double-annotated id outside the sample")
    marked = [r for r in sample if r["segment_id"] in double]
    require(Counter(r["domain"] for r in marked) == {d: DOUBLE_TOTAL for d in DOMAIN_DOCS}, "double count per domain")
    for domain in DOMAIN_DOCS:
        sizes = Counter(r["sample_id"] for r in sample if r["domain"] == domain)
        expected = allocate(dict(sizes), DOUBLE_TOTAL, DOUBLE_DOC_FLOOR)
        require(Counter(r["sample_id"] for r in marked if r["domain"] == domain) == expected, f"double count per document in {domain}")
    for r in marked:
        require(r["kind"] != "signature" and DOUBLE_MIN_CHARS <= len(r["text"]) <= DOUBLE_MAX_CHARS,
                f"{r['segment_id']} is not suitable for double annotation")
    texts = [normalize(r["text"]) for r in sample]
    for i, a in enumerate(texts):
        for j in range(i + 1, len(texts)):
            require(not similar(a, texts[j]), f"near-duplicate pair {ids[i]} / {ids[j]}")
    for segment_id, hit in zip(ids, first_match(texts, [normalize(r["text"]) for r in dev_rows])):
        if hit is not None:
            raise AssertionError(f"{segment_id} duplicates dev segment {dev_rows[hit]['segment_id']}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest(path: Path) -> None:
    """Compare the file with the SHA-256 in the manifest.json next to it, when both exist."""
    manifest = path.parent / "manifest.json"
    if not manifest.exists():
        return
    expected = json.loads(manifest.read_text(encoding="utf-8")).get("sha256", {}).get(path.name)
    if expected is not None and expected != sha256(path):
        raise ValueError(f"{path.name} does not match the SHA-256 recorded in {manifest}")


def write_locked(path: Path, content: str, overwrite: bool, encoding: str = "utf-8") -> None:
    data = content.encode(encoding)
    if path.exists() and path.read_bytes() != data and not overwrite:
        raise SystemExit(f"{path} already exists with different content; pass --overwrite to replace the locked file")
    path.write_bytes(data)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=root / "data/processed/vlsp_clean/public_test_segments.jsonl")
    ap.add_argument("--dev", type=Path, default=root / "data/processed/vlsp_clean/dev_segments.jsonl")
    ap.add_argument("--out-dir", type=Path, default=root / "data/annotations")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files whose content differs")
    args = ap.parse_args()

    check_manifest(args.input)
    check_manifest(args.dev)
    pool_all = load_pool(args.input)
    dev_rows = load_jsonl(args.dev)
    if not dev_rows:
        raise ValueError(f"{args.dev} has no rows, so the dev duplicate review would be skipped")
    overlap = dev_overlap(pool_all, dev_rows)
    if not OVER_TOKEN_LIMIT <= {r["segment_id"] for r in pool_all}:
        raise ValueError("OVER_TOKEN_LIMIT lists a segment_id that is not in the input")
    pool = [{**r, **cues(r["text"])} for r in pool_all
            if r["segment_id"] not in overlap and r["segment_id"] not in OVER_TOKEN_LIMIT]

    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        by_doc[r["sample_id"]].append(r)
    quota: dict[str, int] = {}
    for domain in DOMAIN_DOCS:
        sizes = {d: len(v) for d, v in by_doc.items() if d.startswith(domain + "/")}
        quota.update(allocate(sizes, DOMAIN_TOTAL, DOC_FLOOR))

    kept: list[str] = []
    sample: list[dict] = []
    for domain in DOMAIN_DOCS:
        for doc in sorted(d for d in quota if d.startswith(domain + "/")):
            rng = random.Random(f"{args.seed}:{doc}")  # one stream per document: quotas elsewhere cannot shift it
            sample += draw_document(by_doc[doc], quota[doc], rng, kept)
    double = choose_double(sample, args.seed)
    validate(sample, double, pool_all, dev_rows, quota)

    sample.sort(key=lambda r: (r["domain"], r["sample_id"], r["start"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_fields = list(pool_all[0].keys())
    lines = []
    for r in sample:
        rec = {k: r[k] for k in source_fields}
        rec["double_annotate"] = r["segment_id"] in double
        lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
    out_jsonl = args.out_dir / "test_sample_120.jsonl"
    write_locked(out_jsonl, "".join(lines), args.overwrite)

    csv_lines = [["segment_id", "domain", "kind", "chars", "stratum", "van_ban_cue", "co_quan_cue", "trap_phrase", "double_annotate"]]
    for r in sample:
        csv_lines.append([r["segment_id"], r["domain"], r["kind"], len(r["text"]), r["stratum"], int(r["van_ban_cue"]),
                          int(r["co_quan_cue"]), int(r["trap_phrase"]), int(r["segment_id"] in double)])
    out_csv = args.out_dir / "test_sample_120_sampling.csv"
    import io
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\r\n").writerows(csv_lines)
    write_locked(out_csv, buffer.getvalue(), args.overwrite, encoding="utf-8-sig")

    print(f"seed={args.seed} sampled={len(sample)} double={len(double)} input_sha256={sha256(args.input)[:8]}")
    print("pool:", {d: sum(1 for r in pool if r['domain'] == d) for d in DOMAIN_DOCS},
          "| excluded as near-duplicate of dev:", dict(Counter(r["domain"] for r in pool_all if r["segment_id"] in overlap)),
          "| excluded as over the token limit:", len(OVER_TOKEN_LIMIT))
    print("per document:", dict(Counter(r["sample_id"] for r in sample)))
    print("double per document:", dict(Counter(r["sample_id"] for r in sample if r["segment_id"] in double)))
    print("per stratum:", dict(Counter(r["stratum"] for r in sample)))
    print(f"{out_jsonl.name} sha256={sha256(out_jsonl)}")
    print(f"{out_csv.name} sha256={sha256(out_csv)}")


if __name__ == "__main__":
    main()
