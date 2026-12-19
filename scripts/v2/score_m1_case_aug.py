"""T65 (2): independent scoring of M1-case-aug (T59) against M1-full, with a 2,000-resample bootstrap.

M1-case-aug is a post-hoc extension (trained after the Gate 2 lock to fix lower-case input), so it is reported
next to, never inside, the locked g2-v1 table. Same scorer as T54: legalner_zero.v2.score_extended (exact and
span-IoU >= 0.5), seed 20261215, IntLawNER on VAN_BAN only.

Sets: dev40, test120 and Tier A 160 as written and fully lower-cased (gold offsets unchanged), PAP_NER mt_200 and
test_2000, IntLawNER (VAN_BAN). M1-full predictions: T52 (written case) and T58 (lower case).
The script also compares its micro F1 with V.Anh's t59_eval_vs_m1_full.json.

  python scripts/v2/score_m1_case_aug.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from legalner_zero.score import read_entities  # noqa: E402
from legalner_zero.v2.score_extended import paired_bootstrap, restrict_labels, score_extended  # noqa: E402

SEED = 20261215
N_BOOT = 2000
BOTH = ("CO_QUAN", "VAN_BAN")
O = ROOT / "outputs/v2"
T59_DEFAULT = O / "t59_m1_case_aug_kaggle"
T52_DEFAULT = O / "g2_gliner_kaggle/g2_gliner/predictions"
LOWER_DEFAULT = O / "t58_t61_m1_kaggle/t58_t61_m1/t58_lowercase"
BENCH_DEFAULT = O / "benchmarks"
ANN = ROOT / "data/annotations"


def _resolve_benchmark(base: Path, subdir: str, filename: str) -> Path:
    nested = base / subdir / filename
    return nested if nested.exists() else base / filename


def build_parts(t52: Path, t59: Path, lower: Path, bench: Path) -> dict[str, tuple[Path, Path, Path]]:
    return {
        "dev40": (ANN / "dev40_reviewed_labels.jsonl", t52 / "tier_a/dev40/M1-full__no_context.jsonl",
                  t59 / "t59_m1_case_aug/predictions/tier_a/dev40/M1-case-aug__no_context.jsonl"),
        "test120": (ANN / "test120_reviewed_labels.jsonl", t52 / "tier_a/test120/M1-full__no_context.jsonl",
                    t59 / "t59_m1_case_aug/predictions/tier_a/test120/M1-case-aug__no_context.jsonl"),
        "dev40_lower": (ANN / "dev40_reviewed_labels.jsonl", lower / "M1-full__dev40__lower.jsonl",
                        t59 / "t59_m1_case_aug/predictions/tier_a/dev40_lower/M1-case-aug__no_context.jsonl"),
        "test120_lower": (ANN / "test120_reviewed_labels.jsonl", lower / "M1-full__test120__lower.jsonl",
                          t59 / "t59_m1_case_aug/predictions/tier_a/test120_lower/M1-case-aug__no_context.jsonl"),
        "pap_ner_mt_200": (_resolve_benchmark(bench, "pap_ner", "pap_ner_mt_200.jsonl"),
                           t52 / "tier_b/pap_ner_mt_200/M1-full__no_context.jsonl",
                           t59 / "t59_m1_case_aug/predictions/tier_b/pap_ner_mt_200/M1-case-aug__no_context.jsonl"),
        "pap_ner_test_2000": (_resolve_benchmark(bench, "pap_ner", "pap_ner_test_2000.jsonl"),
                              t52 / "tier_b/pap_ner_test_2000/M1-full__no_context.jsonl",
                              t59 / "t59_m1_case_aug/predictions/tier_b/pap_ner_test_2000/M1-case-aug__no_context.jsonl"),
        "intlawner_test": (_resolve_benchmark(bench, "intlawner", "intlawner_test_mapped.jsonl"),
                           t52 / "tier_c/intlawner_test/M1-full__no_context.jsonl",
                           t59 / "t59_m1_case_aug/predictions/tier_c/intlawner_test/M1-case-aug__no_context.jsonl"),
    }
SECTIONS = {
    "dev40": (["dev40"], BOTH), "test120": (["test120"], BOTH), "tier_a_160": (["dev40", "test120"], BOTH),
    "dev40_lower": (["dev40_lower"], BOTH), "test120_lower": (["test120_lower"], BOTH),
    "tier_a_160_lower": (["dev40_lower", "test120_lower"], BOTH),
    "pap_ner_mt_200": (["pap_ner_mt_200"], BOTH), "pap_ner_test_2000": (["pap_ner_test_2000"], BOTH),
    "intlawner_van_ban": (["intlawner_test"], ("VAN_BAN",)),
}
# V.Anh's T59 comparison keys for the cross-check
VANH = {"tier_a_160": "tier_a_160_orig", "tier_a_160_lower": "tier_a_160_lower", "test120": "test120_orig",
        "pap_ner_test_2000": "pap_ner_2000", "pap_ner_mt_200": "pap_ner_mt_200", "intlawner_van_ban": "intlawner_605_vb"}
METRICS = ("exact_micro_f1", "iou_micro_f1", "exact_CO_QUAN_f1", "exact_VAN_BAN_f1")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--t52-dir", type=Path, default=T52_DEFAULT)
    parser.add_argument("--t59-dir", type=Path, default=T59_DEFAULT)
    parser.add_argument("--t58-lower-dir", type=Path, default=LOWER_DEFAULT)
    parser.add_argument("--benchmarks-dir", type=Path, default=BENCH_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/v2/t65_gd3_official")
    args = parser.parse_args(argv)
    parts_map = build_parts(args.t52_dir, args.t59_dir, args.t58_lower_dir, args.benchmarks_dir)
    log, errors, files = [], [], {}

    def check(ok: bool, msg: str) -> None:
        log.append(f"{'OK  ' if ok else 'FAIL'} {msg}")
        if not ok:
            errors.append(msg)

    sums = args.t59_dir / "t59_m1_case_aug/predictions/SHA256SUMS.txt"
    bad = [n for d, n in (line.split(None, 1) for line in sums.read_text(encoding="utf-8").splitlines() if line.strip())
           if sha256(sums.parent / n.strip().lstrip("*")) != d]
    check(not bad, f"T59 predictions SHA256SUMS.txt {'all match' if not bad else bad}")
    lock = json.loads((ROOT / "configs/v2/locked_eval_g2.json").read_text(encoding="utf-8"))
    data = {}
    for part, (gold_p, full_p, aug_p) in parts_map.items():
        for p in (gold_p, full_p, aug_p):
            files[rel(p)] = sha256(p)
        gold, full, aug = read_entities(gold_p), read_entities(full_p), read_entities(aug_p)
        check(set(gold) == set(full) == set(aug), f"{part}: {len(gold)} gold / {len(full)} M1-full / {len(aug)} case-aug ids")
        data[part] = (gold, full, aug)
    for key, name in (("dev40", "dev40"), ("test120", "test120"), ("pap_ner_mt_200", "pap_ner_mt_200"),
                      ("pap_ner_test_2000", "pap_ner_test_2000"), ("intlawner_test", "intlawner_test")):
        check(files[rel(parts_map[key][0])] == lock["gold"][name]["sha256"], f"gold {name} hash = lock g2-v1")
    # the lower-case runs keep the gold offsets: every lower-case segment must be as long as the written one
    for part, orig in (("dev40_lower", "dev40"), ("test120_lower", "test120")):
        a = {json.loads(x)["segment_id"]: json.loads(x)["text"]
             for x in parts_map[part][2].read_text(encoding="utf-8").splitlines() if x.strip()}
        src = {json.loads(x)["segment_id"]: json.loads(x)["text"] for x in
               (ROOT / f"outputs/v2/g2_eval_inputs/tier_a_{orig}.jsonl").read_text(encoding="utf-8").splitlines()
               if x.strip()}
        check(all(len(a[k]) == len(src[k]) and a[k] == src[k].lower() for k in src),
              f"{part}: text is the lower-cased {orig} input, same length (gold offsets valid)")

    out = {"task": "T65 (2) M1-case-aug", "post_hoc": True,
           "note": "M1-case-aug (T59) was trained after the g2-v1 lock; reported beside the locked table only.",
           "bootstrap": {"n_resamples": N_BOOT, "seed": SEED}, "sections": {}}
    vanh = json.loads((args.t59_dir / "t59_eval_vs_m1_full.json").read_text(encoding="utf-8"))["comparisons"]
    mismatches = 0
    for sec, (parts, labels) in SECTIONS.items():
        gold, full, aug = {}, {}, {}
        for p in parts:
            g, f, a = data[p]
            prefix = f"{p}::" if len(parts) > 1 else ""
            gold.update({prefix + k: v for k, v in g.items()})
            full.update({prefix + k: v for k, v in f.items()})
            aug.update({prefix + k: v for k, v in a.items()})
        gold, full, aug = (restrict_labels(x, labels) for x in (gold, full, aug))
        sf, sa = score_extended(gold, full), score_extended(gold, aug)
        boot = paired_bootstrap(gold, full, aug, n_resamples=N_BOOT, seed=SEED)
        out["sections"][sec] = {"segments": len(gold), "labels": list(labels), "M1-full": sf, "M1-case-aug": sa,
                                "paired_bootstrap": boot}
        if sec in VANH:
            for name, mine in (("m1_full", sf), ("m1_case_aug", sa)):
                theirs = vanh[VANH[sec]][name]["micro"]["exact"]["f1"]
                ok = abs(theirs - mine["micro"]["exact"]["f1"]) < 1e-9
                mismatches += not ok
                log.append(f"{'OK  ' if ok else 'DIFF'} {sec} {name}: exact micro F1 {mine['micro']['exact']['f1']:.4f}"
                           f" (V.Anh {theirs:.4f})")
    out["vanh_crosscheck_mismatches"] = mismatches
    out["input_files_sha256"] = dict(sorted(files.items()))
    out["check"] = {"errors": errors, "n_errors": len(errors)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "m1_case_aug_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                                          encoding="utf-8")
    lines = log + [f"ERROR: {e}" for e in errors] + [f"errors: {len(errors)}"]
    (args.out_dir / "m1_case_aug_check_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
