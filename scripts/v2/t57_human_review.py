"""T57 (i): human review of the bilingual labels, replacing the Claude-only review.

make:  draw 30 public_test entity pairs (only the high-agreement statuses used as M-ETA en_refs, stratified by status)
       and 30 of the 60 held-out gold samples (gold_en written by Claude), and write one CSV sheet for a human reviewer
       (UTF-8 with BOM, opens in Excel). Draws are seeded and reproducible.
score: read the filled sheet and report the share judged correct per part and status, with a Wilson 95% interval.

The reviewer fills `nguoi_ra_ket_luan` with one of: dung (correct), sai (wrong), mot_phan (EN phrase cut or too
long but the right entity), khong_ro (cannot tell), and may write the right English in `ban_dung_neu_sai`.

  python scripts/v2/t57_human_review.py make --beads .../beads.jsonl.gz --heldout .../heldout_60_gold.jsonl \
      --out outputs/v2/t57_human_review/phieu_ra_tay_60.csv
  python scripts/v2/t57_human_review.py score --sheet outputs/v2/t57_human_review/phieu_ra_tay_60.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261219
STATUS_QUOTA = {"both": 12, "vi2en": 10, "relinked": 6, "known_pair": 2}
VERDICTS = {"dung", "sai", "mot_phan", "khong_ro"}
FIELDS = ["id", "phan", "nguon", "status", "segment_or_bead", "label", "vi", "en_de_xuat", "ngu_canh_vi",
          "ngu_canh_en", "nguoi_ra_ket_luan", "ban_dung_neu_sai", "ghi_chu"]


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def window(text: str, start: int, end: int, width: int = 120) -> str:
    left = max(0, start - width)
    right = min(len(text), end + width)
    snippet = text[left:start] + "[[" + text[start:end] + "]]" + text[end:right]
    return re.sub(r"\s+", " ", ("…" if left else "") + snippet + ("…" if right < len(text) else ""))


def make(args: argparse.Namespace) -> int:
    rng = random.Random(SEED)
    pool: dict[str, list[dict]] = defaultdict(list)
    for b in read_jsonl(args.beads):
        if b["split"] != "public_test" or b.get("excluded"):
            continue
        for p in b["pairs"]:
            if p["status"] in STATUS_QUOTA:
                ve, ee = b["vi_entities"][p["vi"]], b["en_entities"][p["en"]] if p.get("en") is not None else None
                pool[p["status"]].append({
                    "nguon": f"bilingual_labels public_test ({b['sample_id']})",
                    "status": p["status"], "segment_or_bead": f"{b['sample_id']}#{b['bead']}", "label": p["label"],
                    "vi": p["vi_text"], "en_de_xuat": p["en_text"],
                    "ngu_canh_vi": window(b["vi_text"], ve["start"], ve["end"]),
                    "ngu_canh_en": window(b["en_text"], ee["start"], ee["end"]) if ee else b["en_text"][:300],
                })
    rows = []
    for status, quota in STATUS_QUOTA.items():
        rows += [{**r, "phan": "A_public_test"} for r in rng.sample(pool[status], min(quota, len(pool[status])))]
    if len(rows) < 30:  # known_pair is rare in public test; fill from vi2en
        extra = [r for r in pool["vi2en"] if r not in rows]
        rows += [{**r, "phan": "A_public_test"} for r in rng.sample(extra, 30 - len(rows))]
    gold = read_jsonl(args.heldout)
    context = {}
    if args.bitext and args.bitext.exists():
        for r in read_jsonl(args.bitext):
            context.setdefault((r["segment_id"], int(r["entity_index"])), (r.get("vi_sentence", ""), r.get("en_text", "")))
    for g in rng.sample(gold, 30):
        en = [x for x in [g.get("gold_en"), *g.get("gold_alt", [])] if x]
        vi_ctx, en_ctx = context.get((g["segment_id"], int(g["entity_index"])), ("", ""))
        rows.append({
            "phan": "B_gold60", "nguon": "heldout_60_gold (Claude)", "status": "gold_claude",
            "segment_or_bead": g["segment_id"], "label": g["label"], "vi": g["vi"],
            "en_de_xuat": " | ".join(en) if en else f"(KHÔNG CÓ cặp EN hợp lệ: {g.get('note', '')})",
            "ngu_canh_vi": re.sub(r"\s+", " ", vi_ctx), "ngu_canh_en": re.sub(r"\s+", " ", en_ctx),
            "ghi_chu": f"Claude: {g['note']}" if g.get("note") else "",
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({**{k: "" for k in FIELDS}, **r, "id": f"R{i:02d}"})
    print(f"wrote {len(rows)} rows to {args.out} ({Counter(r['status'] for r in rows)})")
    return 0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def score(args: argparse.Namespace) -> int:
    with args.sheet.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    bad = [r["id"] for r in rows if r["nguoi_ra_ket_luan"].strip() not in VERDICTS]
    groups: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        v = r["nguoi_ra_ket_luan"].strip()
        for key in (r["phan"], f"{r['phan']}|{r['status']}", "tat_ca"):
            groups[key][v] += 1
    out = {"sheet": str(args.sheet), "rows": len(rows), "unfilled_or_invalid": bad, "groups": {}}
    for key, c in sorted(groups.items()):
        n = sum(c[v] for v in VERDICTS if v != "khong_ro")
        out["groups"][key] = {**dict(c), "strict_correct": c["dung"], "judged": n,
                              "strict_precision": round(c["dung"] / n, 4) if n else None,
                              "strict_wilson95": wilson(c["dung"], n),
                              "lenient_precision": round((c["dung"] + c["mot_phan"]) / n, 4) if n else None}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--beads", type=Path, required=True)
    m.add_argument("--heldout", type=Path, required=True)
    m.add_argument("--bitext", type=Path, help="entity_bitext.jsonl: VI sentence and aligned EN for the gold samples")
    m.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--sheet", type=Path, required=True)
    s.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    return make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
