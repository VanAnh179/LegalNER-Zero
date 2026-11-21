"""Sample 40 dev segments for pilot annotation (task T03).

Reads the Intellectual-Property dev segments, draws a stratified sample that
spreads over the 4 documents and mixes entity-likely and entity-free segments,
then marks 10 segments for independent double annotation.

Outputs (default: data/annotations/):
  dev_sample_40.jsonl         original segment fields + `double_annotate`
                              (this is what annotators open; no sampling hints)
  dev_sample_40_sampling.csv  stratum and regex cues per segment (sampling log,
                              kept apart so annotators are not primed)

Standard library only. Re-running with the same input and seed gives the same
sample.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261119

# Segments per document: floor of 8 so the smallest document is still
# represented, the largest document (173, 430 segments) gets the most.
DOC_QUOTA = {
    "So_huu_tri_tue/173": 14,
    "So_huu_tri_tue/79": 9,
    "So_huu_tri_tue/92": 9,
    "So_huu_tri_tue/35": 8,
}
# Segments per document for double annotation (10 in total = 25% of 40).
DOUBLE_QUOTA = {
    "So_huu_tri_tue/173": 3,
    "So_huu_tri_tue/79": 2,
    "So_huu_tri_tue/92": 3,
    "So_huu_tri_tue/35": 2,
}
# Per document: how many entity-likely segments and how many hard negatives
# (the rest of the quota is plain negatives). 28 entity-likely / 12 negative.
ENTITY_QUOTA = {
    "So_huu_tri_tue/173": 10,
    "So_huu_tri_tue/79": 6,
    "So_huu_tri_tue/92": 6,
    "So_huu_tri_tue/35": 6,
}
HARD_NEG_QUOTA = {
    "So_huu_tri_tue/173": 2,
    "So_huu_tri_tue/79": 1,
    "So_huu_tri_tue/92": 2,
    "So_huu_tri_tue/35": 1,
}
MIN_CHARS, MAX_CHARS = 30, 800
MAX_PREAMBLE_PER_DOC = 2

# Keep the original pre-shuffle exclusions to reproduce the published sample.
INITIAL_GUIDE_SEGMENTS = {
    "So_huu_tri_tue/35:SEG_000004",
    "So_huu_tri_tue/35:SEG_000012",
    "So_huu_tri_tue/173:SEG_000152",
    "So_huu_tri_tue/173:SEG_000346",
}
# Exclude all worked examples when selecting rows, including later T01 examples.
GUIDE_SEGMENTS = INITIAL_GUIDE_SEGMENTS | {
    "So_huu_tri_tue/79:SEG_000008",
    "So_huu_tri_tue/173:SEG_000114",
}

# The garbled letterhead was already omitted before drawing the published subset.
GARBLED_LETTERHEAD = "So_huu_tri_tue/35:SEG_000000"
DOUBLE_EXCLUDE = {
    GARBLED_LETTERHEAD,
    "So_huu_tri_tue/173:SEG_001008",  # Unnumbered historical regulations.
    "So_huu_tri_tue/79:SEG_000056",  # Units within a program.
}

CAP = r"[A-ZÀ-ỸĐ]"
# Rough cues for "may contain an entity". They only decide where to sample
# from; real labels come from annotators.
VAN_BAN_CUE = re.compile(
    r"\b(?:Bộ luật|Luật|Pháp lệnh|Nghị định|Nghị quyết|Thông tư(?: liên tịch)?|Quyết định|Chỉ thị|Hiến pháp"
    r"|Công ước|Hiệp ước|Hiệp định|Thoả ước|Thỏa ước)\s+(?!này\b|đó\b|khác\b)(?:số\b|\d|ngày\b|" + CAP + r")",
    re.U,
)
# Named regulations without a number ("Điều lệ … năm 1981", "pháp lệnh … ngày 28 tháng 1 năm 1989").
VAN_BAN_UNNUMBERED = re.compile(r"\b(?:Điều lệ|[Pp]háp lệnh)\s[^;.]{0,80}?(?:ngày|năm)\s+\d", re.U)
VAN_BAN_ALLCAPS =re.compile(r"\b(?:LUẬT|NGHỊ ĐỊNH|THÔNG TƯ|QUYẾT ĐỊNH|NGHỊ QUYẾT)\s+(?:SỐ\b|\d|" + CAP + r")")
CO_QUAN_CUE = re.compile(
    r"\b(?:Bộ(?!\s+(?i:trưởng|luật|này))|Chính phủ|Quốc hội|Ủy ban nhân dân|Uỷ ban nhân dân|Tòa án|Toà án"
    r"|Viện kiểm sát|Tổng cục|Cục|Sở(?!\s+hữu)|Thanh tra|Hải quan|Văn phòng|Hội đồng|Công đoàn|Ngân hàng"
    r"|Kho bạc|Ban|Hội|Liên minh|Tổ chức)\s+(?:" + CAP + r"|nhân dân tối cao|nhân dân cấp)"
    r"|\b(?:WIPO|WTO|UPOV|UBND|VCCI)\b"
    r"|\b(?:Chính phủ|Quốc hội)\b"
    # headings and letterheads written in capitals
    r"|\b(?:BỘ|CHÍNH PHỦ|QUỐC HỘI|ỦY BAN NHÂN DÂN|UỶ BAN NHÂN DÂN|TÒA ÁN|TOÀ ÁN|VIỆN KIỂM SÁT|TỔNG CỤC)\b",
    re.U,
)
# Generic phrases the guide says NOT to label: they make good hard negatives.
TRAP = re.compile(
    r"cơ quan có thẩm quyền|cơ quan nhà nước|cơ quan, tổ chức|cơ quan thuế|cơ quan ngang|(?:Luật|Nghị định|Thông tư|Quyết định) này"
    r"|luật khác|văn bản quy phạm pháp luật|điều ước quốc tế|\bcác bộ\b|\bBộ trưởng\b|\bNhà nước\b",
    re.I,
)


def cues(text: str) -> dict:
    vb = bool(VAN_BAN_CUE.search(text) or VAN_BAN_ALLCAPS.search(text) or VAN_BAN_UNNUMBERED.search(text))
    cq = bool(CO_QUAN_CUE.search(text))
    trap = bool(TRAP.search(text))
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


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if {row["sample_id"] for row in rows} != DOC_QUOTA.keys() or any(
        (row["split"], row["domain"]) != ("dev", "So_huu_tri_tue") for row in rows
    ):
        raise ValueError("Expected the four Intellectual-Property documents from vlsp_clean/dev_segments.jsonl")
    if len({row["segment_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate segment_id in the dev input")
    return rows


def eligible(row: dict) -> bool:
    return (
        row["kind"] in ("body", "list")
        and MIN_CHARS <= len(row["text"]) <= MAX_CHARS
        and row["segment_id"] not in INITIAL_GUIDE_SEGMENTS
    )


def is_preamble(row: dict) -> bool:
    return row["section_id"].endswith(":preamble")


def pick(candidates: list[dict], n: int, chosen: list[dict], rng: random.Random, doc_preamble: int) -> list[dict]:
    """Pick n rows, favouring sections that are still unrepresented."""
    out: list[dict] = []
    per_section = Counter(r["section_id"] for r in chosen)
    pool = sorted(candidates, key=lambda r: r["segment_id"])
    rng.shuffle(pool)
    while len(out) < n and pool:
        pool.sort(key=lambda r: per_section[r["section_id"]])  # stable: keeps shuffled order inside ties
        row = pool.pop(0)
        if row["segment_id"] in GUIDE_SEGMENTS:
            continue
        if is_preamble(row):
            if doc_preamble >= MAX_PREAMBLE_PER_DOC:
                continue
            doc_preamble += 1
        out.append(row)
        per_section[row["section_id"]] += 1
    return out


def stratified_sample(rows: list[dict], rng: random.Random) -> list[dict]:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if eligible(r):
            by_doc[r["sample_id"]].append({**r, **cues(r["text"])})
    sample: list[dict] = []
    for doc, quota in DOC_QUOTA.items():
        pool = by_doc[doc]
        chosen: list[dict] = []
        used = lambda: {r["segment_id"] for r in chosen}  # noqa: E731
        n_entity = ENTITY_QUOTA[doc]
        n_hard = HARD_NEG_QUOTA[doc]
        n_plain = quota - n_entity - n_hard
        preamble = lambda: sum(is_preamble(r) for r in chosen)  # noqa: E731

        # Entity-likely: aim for a balanced mix of both-labels / van_ban-only / co_quan-only.
        split = [("entity_both", n_entity // 3 + (n_entity % 3 > 0)),
                 ("entity_van_ban", n_entity // 3 + (n_entity % 3 > 1)),
                 ("entity_co_quan", n_entity // 3)]
        short = 0
        for stratum, k in split:
            cand = [r for r in pool if r["stratum"] == stratum and r["segment_id"] not in used()]
            got = pick(cand, k, chosen, rng, preamble())
            chosen += got
            short += k - len(got)
        if short:  # a stratum ran dry in this document: refill from the other entity strata
            cand = [r for r in pool if r["stratum"].startswith("entity") and r["segment_id"] not in used()]
            chosen += pick(cand, short, chosen, rng, preamble())

        for stratum, k in (("hard_negative", n_hard), ("plain_negative", n_plain)):
            cand = [r for r in pool if r["stratum"] == stratum and r["segment_id"] not in used()]
            got = pick(cand, k, chosen, rng, preamble())
            chosen += got
            if len(got) < k:  # fall back to the other negative stratum
                other = [r for r in pool if r["stratum"].endswith("negative") and r["segment_id"] not in used()]
                chosen += pick(other, k - len(got), chosen, rng, preamble())
        assert len(chosen) == quota, (doc, len(chosen), quota)
        sample += chosen
    return sample


def choose_double(sample: list[dict], rng: random.Random) -> set[str]:
    """Pick 10 segments for double annotation with coverage constraints."""
    ids_by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in sample:
        if r["segment_id"] != GARBLED_LETTERHEAD:
            ids_by_doc[r["sample_id"]].append(r)
    for _ in range(50000):
        picked: list[dict] = []
        for doc, k in DOUBLE_QUOTA.items():
            picked += rng.sample(ids_by_doc[doc], k)
        picked_ids = {r["segment_id"] for r in picked}
        if DOUBLE_EXCLUDE & picked_ids:
            continue
        n_vb = sum(r["van_ban_cue"] for r in picked)
        n_cq = sum(r["co_quan_cue"] for r in picked)
        neg = [r for r in picked if r["stratum"].endswith("negative")]
        ok = (
            n_vb >= 4
            and n_cq >= 4
            and len(neg) in (2, 3)
            and any(r["stratum"] == "hard_negative" for r in neg)
            and any(r["stratum"] == "plain_negative" for r in neg)
            and any(r["kind"] == "list" for r in picked)
            and any(r["kind"] == "body" for r in picked)
            and sum(is_preamble(r) for r in picked) <= 2
        )
        if ok:
            return picked_ids
    raise RuntimeError("no valid double-annotation subset found")


def validate(sample: list[dict], double: set[str], source: list[dict]) -> None:
    src = {r["segment_id"]: r for r in source}
    assert len(sample) == 40 and len({r["segment_id"] for r in sample}) == 40
    assert Counter(r["sample_id"] for r in sample) == DOC_QUOTA
    assert len(double) == 10 and double <= {r["segment_id"] for r in sample}
    assert not GUIDE_SEGMENTS & {r["segment_id"] for r in sample}
    assert not DOUBLE_EXCLUDE & double
    for r in sample:
        s = src[r["segment_id"]]
        assert all(r[k] == s[k] for k in s), r["segment_id"]  # fields copied unchanged


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=root / "data/processed/vlsp_clean/dev_segments.jsonl")
    ap.add_argument("--out-dir", type=Path, default=root / "data/annotations")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rows = load(args.input)
    rng = random.Random(args.seed)
    sample = stratified_sample(rows, rng)
    double = choose_double(sample, rng)
    validate(sample, double, rows)

    # Reading order: by document, then position in the document.
    sample.sort(key=lambda r: (r["sample_id"], r["start"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_fields = list(rows[0].keys())
    with (args.out_dir / "dev_sample_40.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in sample:
            rec = {k: r[k] for k in source_fields}
            rec["double_annotate"] = r["segment_id"] in double
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (args.out_dir / "dev_sample_40_sampling.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "stratum", "van_ban_cue", "co_quan_cue", "trap_phrase", "double_annotate"])
        for r in sample:
            w.writerow([r["segment_id"], r["stratum"], int(r["van_ban_cue"]), int(r["co_quan_cue"]),
                        int(r["trap_phrase"]), int(r["segment_id"] in double)])

    print(f"seed={args.seed} sampled={len(sample)} double={len(double)}")
    print("per document:", dict(Counter(r["sample_id"] for r in sample)))
    print("per stratum:", dict(Counter(r["stratum"] for r in sample)))
    print("double per document:", dict(Counter(r["sample_id"] for r in sample if r["segment_id"] in double)))


if __name__ == "__main__":
    main()
