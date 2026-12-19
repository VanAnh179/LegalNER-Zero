"""T54: official, independent Gate 2 scoring of every T52 (GLiNER) and T53 (Qwen, M3) prediction.

Everything is scored with legalner_zero.v2.score_extended (exact and span-IoU >= 0.5) and a
2,000-resample bootstrap (seed 20261215) against the gold files pinned in
configs/v2/locked_eval_g2.json. Nothing is tuned here: thresholds, checkpoints and context
modes were fixed in the lock before inference.

Outputs (under --out-dir):
  g2_official_scores.json      every score, CI, paired comparison, ablation and long-span table
  pap_boundary_audit_20.jsonl  20 PAP_NER boundary mismatches (M1-full vs gold) for the v9 audit
  check_log.txt                input hashes and consistency checks (0 errors expected)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from legalner_zero.score import read_entities  # noqa: E402
from legalner_zero.v2.score_extended import (  # noqa: E402
    iou,
    paired_bootstrap,
    restrict_labels,
    score_extended,
)

SEED = 20261215
N_BOOT = 2000
BOTH = ("CO_QUAN", "VAN_BAN")
VB = ("VAN_BAN",)
GLINER_TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")  # GLiNER's word splitter (max_width counts these)
LONG_SPAN_TOKENS = 12

# Systems: name -> (family, file stem inside the tier/input folder)
GLINER = {"B1": "B1__no_context", "M1-mono": "M1-mono__no_context", "M1-biling": "M1-biling__no_context",
          "M1-full": "M1-full__no_context"}
QWEN = {"M2-raw": ("g2_qwen_m2", "M2__heading_only__raw"), "M2+View3": ("g2_qwen_m2", "M2__heading_only__view3"),
        "B2-raw": ("g2_qwen_b2", "B2__heading_only__raw"), "B2+View3": ("g2_qwen_b2", "B2__heading_only__view3"),
        "M3-cascade-raw": ("m3_cascade", "M3-cascade__raw"), "M3-cascade+View3": ("m3_cascade", "M3-cascade__view3")}
ABLATION_MODES = ["no_context", "heading_only", "neighbors_only", "full_b", "selective_gating"]
TIER = {"dev40": "tier_a", "test120": "tier_a", "pap_ner_test_2000": "tier_b", "pap_ner_mt_200": "tier_b",
        "pap_ner_test_full": "tier_b", "pap_ner_b2_500": "tier_b", "intlawner_test": "tier_c"}

# Eval sections: name -> (inputs, labels)
SECTIONS = {
    "tier_a_dev40": (["dev40"], BOTH),
    "tier_a_test120": (["test120"], BOTH),
    "tier_a_combined_160": (["dev40", "test120"], BOTH),
    "tier_b_pap_ner_test_2000": (["pap_ner_test_2000"], BOTH),
    "tier_b_pap_ner_mt_200": (["pap_ner_mt_200"], BOTH),
    "tier_b_pap_ner_b2_500": (["pap_ner_b2_500"], BOTH),
    "tier_b_pap_ner_test_full": (["pap_ner_test_full"], BOTH),
    "tier_c_intlawner_van_ban": (["intlawner_test"], VB),
}

# Paired comparisons: (section, A, B). B - A > 0 means B is better.
PAIRS = [
    ("tier_a_test120", "B0-v1-A", "M1-full"), ("tier_a_test120", "B0-v1-B", "M1-full"),
    ("tier_a_test120", "B0-v1-B", "M1-mono"), ("tier_a_test120", "B0-v1-B", "M2+View3"),
    ("tier_a_test120", "B0-v1-B", "B2+View3"), ("tier_a_test120", "B0-v1-B", "M3-cascade+View3"),
    ("tier_a_test120", "B0-v1-B", "B1"),
    ("tier_a_combined_160", "B1", "M1-full"), ("tier_a_combined_160", "M1-mono", "M1-full"),
    ("tier_a_combined_160", "M1-biling", "M1-full"), ("tier_a_combined_160", "M1-full", "M2-raw"),
    ("tier_a_combined_160", "M1-full", "M2+View3"), ("tier_a_combined_160", "M1-full", "B2+View3"),
    ("tier_a_combined_160", "M1-full", "M3-cascade+View3"), ("tier_a_combined_160", "M2-raw", "M2+View3"),
    ("tier_b_pap_ner_test_2000", "B1", "M1-full"), ("tier_b_pap_ner_test_2000", "M1-full", "M2-raw"),
    ("tier_b_pap_ner_test_2000", "M1-full", "M3-cascade-raw"), ("tier_b_pap_ner_test_2000", "M1-mono", "M1-full"),
    ("tier_b_pap_ner_mt_200", "B1", "M1-full"), ("tier_b_pap_ner_mt_200", "M1-full", "M2-raw"),
    ("tier_b_pap_ner_b2_500", "M1-full", "B2-raw"), ("tier_b_pap_ner_test_full", "B1", "M1-full"),
    ("tier_c_intlawner_van_ban", "B1", "M1-full"), ("tier_c_intlawner_van_ban", "M1-full", "M2-raw"),
    ("tier_c_intlawner_van_ban", "M1-full", "B2-raw"), ("tier_c_intlawner_van_ban", "M1-full", "M3-cascade-raw"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_benchmark(base: Path, subdir: str, filename: str) -> Path:
    nested = base / subdir / filename
    return nested if nested.exists() else base / filename


class Store:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.log: list[str] = []
        self.errors: list[str] = []
        lock = json.loads((ROOT / "configs/v2/locked_eval_g2.json").read_text(encoding="utf-8"))
        self.lock = lock
        pap = args.pap_gold_dir
        self.gold_path = {
            "dev40": ROOT / lock["gold"]["dev40"]["file"],
            "test120": ROOT / lock["gold"]["test120"]["file"],
            "pap_ner_test_2000": _resolve_benchmark(pap, "pap_ner", "pap_ner_test_2000.jsonl"),
            "pap_ner_mt_200": _resolve_benchmark(pap, "pap_ner", "pap_ner_mt_200.jsonl"),
            "pap_ner_test_full": _resolve_benchmark(pap, "pap_ner", "pap_ner_test_full.jsonl"),
            "intlawner_test": _resolve_benchmark(pap, "intlawner", "intlawner_test_mapped.jsonl"),
        }
        for key, path in self.gold_path.items():
            want = lock["gold"][key]["sha256"]
            got = sha256(path)
            ok = got == want
            self.log.append(f"gold {key}: {path.name} sha256 {got[:16]} {'OK' if ok else 'MISMATCH (lock ' + want[:16] + ')'}")
            if not ok:
                self.errors.append(f"gold hash mismatch: {key}")
        self._gold: dict[str, dict] = {}
        self.pred_files: dict[str, str] = {}

    def gold(self, inp: str) -> dict:
        if inp not in self._gold:
            if inp == "pap_ner_b2_500":
                full = self.gold("pap_ner_test_2000")
                ids = set(read_entities(self.pred_path("B2-raw", inp)))
                self._gold[inp] = {k: v for k, v in full.items() if k in ids}
            else:
                self._gold[inp] = read_entities(self.gold_path[inp])
        return self._gold[inp]

    def pred_path(self, system: str, inp: str) -> Path:
        tier = TIER[inp]
        if system in GLINER:
            return self.args.t52_dir / tier / inp / f"{GLINER[system]}.jsonl"
        if system.startswith("ctx:"):
            return self.args.t52_dir / tier / inp / f"M1-full__{system[4:]}.jsonl"
        if system in QWEN:
            folder, stem = QWEN[system]
            direct = self.args.t53_dir / folder / "predictions" / tier / inp / f"{stem}.jsonl"
            if direct.exists():
                return direct
            nested_parent = {"g2_qwen_m2": "m2", "g2_qwen_b2": "b2"}.get(folder)
            if nested_parent:
                nested = self.args.t53_dir / nested_parent / folder / "predictions" / tier / inp / f"{stem}.jsonl"
                if nested.exists():
                    return nested
            return direct
        if system == "B0-v1-A":
            return self.args.v1_dir / "pred_A_all.jsonl"
        if system == "B0-v1-B":
            return self.args.v1_dir / "pred_B_all.jsonl"
        raise KeyError(system)

    def available(self, system: str, inp: str) -> bool:
        if system.startswith("B0-v1"):
            return inp == "test120"
        if inp == "pap_ner_b2_500" and system not in ("B2-raw", "B2+View3"):
            return self.available(system, "pap_ner_test_2000")  # sliced from the 2000-row run
        return self.pred_path(system, inp).exists()

    def pred(self, system: str, inp: str) -> dict:
        gold = self.gold(inp)
        if inp == "pap_ner_b2_500" and system not in ("B2-raw", "B2+View3"):
            full = read_entities(self.pred_path(system, "pap_ner_test_2000"))
            return {k: v for k, v in full.items() if k in gold}
        path = self.pred_path(system, inp)
        self.pred_files.setdefault(path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path), sha256(path))
        pred = read_entities(path)
        if set(pred) != set(gold):
            self.errors.append(
                f"segment ids differ for {system} on {inp}: pred {len(pred)} gold {len(gold)}"
            )
        return pred

    def load(self, system: str, inputs: list[str], labels: tuple[str, ...]) -> tuple[dict, dict] | None:
        if not all(self.available(system, i) for i in inputs):
            return None
        gold, pred = {}, {}
        for inp in inputs:
            gold.update(self.gold(inp))
            pred.update(self.pred(system, inp))
        return restrict_labels(gold, labels), restrict_labels(pred, labels)


def all_systems() -> list[str]:
    return ["B0-v1-A", "B0-v1-B", *GLINER, *QWEN]


def compact_boot(boot: dict, key: str) -> dict:
    return {name: entry[key] for name, entry in boot["metrics"].items()}


def score_sections(store: Store) -> dict:
    out = {}
    for sec, (inputs, labels) in SECTIONS.items():
        out[sec] = {"inputs": inputs, "labels": list(labels), "systems": {}}
        for system in all_systems():
            loaded = store.load(system, inputs, labels)
            if loaded is None:
                continue
            gold, pred = loaded
            result = score_extended(gold, pred)
            boot = paired_bootstrap(gold, pred, n_resamples=N_BOOT, seed=SEED)
            out[sec]["systems"][system] = {"score": result, "ci95": compact_boot(boot, "A")}
        out[sec]["n_segments"] = len(store.load("M1-full", inputs, labels)[0])
    return out


def paired(store: Store, pairs) -> dict:
    out = {}
    for sec, a, b in pairs:
        inputs, labels = SECTIONS[sec]
        la, lb = store.load(a, inputs, labels), store.load(b, inputs, labels)
        if la is None or lb is None:
            store.errors.append(f"pair {sec} {a} vs {b}: missing predictions")
            continue
        boot = paired_bootstrap(la[0], la[1], lb[1], n_resamples=N_BOOT, seed=SEED)
        out[f"{sec}|{b}_vs_{a}"] = {
            "section": sec, "A": a, "B": b,
            "metrics": {
                name: {"B_minus_A_ci95": e["B_minus_A"], "p_B_not_better": e["p_B_not_better"]}
                for name, e in boot["metrics"].items()
            },
        }
    return out


def ablation(store: Store) -> dict:
    out = {}
    for sec in ("tier_a_dev40", "tier_a_test120", "tier_a_combined_160"):
        inputs, labels = SECTIONS[sec]
        out[sec] = {}
        base = store.load("M1-full", inputs, labels)
        for mode in ABLATION_MODES:
            system = "M1-full" if mode == "no_context" else f"ctx:{mode}"
            gold, pred = store.load(system, inputs, labels)
            entry = {"score": score_extended(gold, pred)}
            if mode != "no_context":
                boot = paired_bootstrap(base[0], base[1], pred, n_resamples=N_BOOT, seed=SEED)
                entry["vs_no_context"] = {
                    name: {"B_minus_A_ci95": e["B_minus_A"], "p_B_not_better": e["p_B_not_better"]}
                    for name, e in boot["metrics"].items()
                }
            out[sec][mode] = entry
    return out


def n_tokens(text: str) -> int:
    return len(GLINER_TOKEN_RE.findall(text))


def segment_texts(store: Store, inp: str) -> dict[str, str]:
    """Segment text from the label-free eval inputs (the dev40/test120 gold files carry no text)."""
    inp = "pap_ner_test_2000" if inp == "pap_ner_b2_500" else inp
    path = store.args.eval_inputs_dir / f"{TIER[inp]}_{inp}.jsonl"
    want = store.lock["eval_inputs"][TIER[inp]][inp]["sha256"]
    if sha256(path) != want:
        store.errors.append(f"eval input hash mismatch: {path.name}")
    texts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            texts[row["segment_id"]] = row["text"]
    return texts


def exact_binomial_two_sided(k: int, n: int) -> float | None:
    """McNemar exact test on discordant pairs (two-sided binomial, p = 0.5)."""
    if n == 0:
        return None
    from math import comb
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def long_spans(store: Store) -> dict:
    """Gold entities longer than 12 GLiNER tokens (M1's max_width): hit rates per system, M1 vs M2."""
    out = {}
    groups = {
        "tier_a_combined_160": (["dev40", "test120"], BOTH),
        "tier_b_pap_ner_test_2000": (["pap_ner_test_2000"], BOTH),
        "tier_b_pap_ner_mt_200": (["pap_ner_mt_200"], BOTH),
        "tier_c_intlawner_van_ban": (["intlawner_test"], VB),
    }
    for sec, (inputs, labels) in groups.items():
        texts = {}
        for inp in inputs:
            texts.update(segment_texts(store, inp))
        gold = restrict_labels({k: v for i in inputs for k, v in store.gold(i).items()}, labels)
        long_gold = [
            (sid, span) for sid, spans in sorted(gold.items()) for span in sorted(spans)
            if n_tokens(texts[sid][span[0]:span[1]]) > LONG_SPAN_TOKENS
        ]
        entry = {"n_gold_entities": sum(len(v) for v in gold.values()), "n_long_gold": len(long_gold), "systems": {}}
        hits: dict[str, dict[str, list[bool]]] = {}
        for system in all_systems():
            loaded = store.load(system, inputs, labels)
            if loaded is None:
                continue
            _, pred = loaded
            ex, io = [], []
            for sid, span in long_gold:
                ps = pred.get(sid, set())
                ex.append(span in ps)
                io.append(any(p[2] == span[2] and iou(p, span) >= 0.5 for p in ps))
            long_pred = sum(1 for sid, spans in pred.items() for p in spans
                            if n_tokens(texts[sid][p[0]:p[1]]) > LONG_SPAN_TOKENS)
            hits[system] = {"exact": ex, "iou": io}
            entry["systems"][system] = {
                "exact_hits": sum(ex), "iou_hits": sum(io), "predicted_spans_over_12_tokens": long_pred,
            }
        mcnemar = {}
        for m2 in ("M2-raw", "M2+View3", "M3-cascade-raw", "M3-cascade+View3", "B2-raw", "B2+View3"):
            if m2 not in hits or "M1-full" not in hits:
                continue
            for kind in ("exact", "iou"):
                a, b = hits["M1-full"][kind], hits[m2][kind]
                only_m1 = sum(x and not y for x, y in zip(a, b))
                only_m2 = sum(y and not x for x, y in zip(a, b))
                mcnemar[f"M1-full_vs_{m2}_{kind}"] = {
                    "only_M1": only_m1, "only_other": only_m2,
                    "p_two_sided": exact_binomial_two_sided(only_m1, only_m1 + only_m2),
                }
        entry["mcnemar"] = mcnemar
        entry["examples"] = [
            {"segment_id": sid, "label": span[2], "tokens": n_tokens(texts[sid][span[0]:span[1]]),
             "text": texts[sid][span[0]:span[1]],
             "exact_hit": {s: hits[s]["exact"][i] for s in ("M1-full", "M2-raw", "M2+View3") if s in hits}}
            for i, (sid, span) in enumerate(long_gold[:25])
        ]
        out[sec] = entry
    return out


def boundary_audit(store: Store, n: int = 20) -> tuple[list[dict], dict]:
    """Sample PAP_NER boundary mismatches: M1-full span overlaps gold (same label, IoU >= 0.5), not exact."""
    inp = "pap_ner_test_2000"
    texts = segment_texts(store, inp)
    gold = store.gold(inp)
    pred = store.pred("M1-full", inp)
    cases = []
    for sid in sorted(gold):
        for g in sorted(gold[sid]):
            for p in sorted(pred.get(sid, set())):
                if p != g and p[2] == g[2] and iou(p, g) >= 0.5:
                    t = texts[sid]
                    cases.append({
                        "segment_id": sid, "label": g[2], "iou": round(iou(p, g), 3),
                        "gold": t[g[0]:g[1]], "pred_M1_full": t[p[0]:p[1]],
                        "gold_span": [g[0], g[1]], "pred_span": [p[0], p[1]],
                        "gold_longer": (g[1] - g[0]) > (p[1] - p[0]), "text": t,
                    })
    rng = random.Random(SEED)
    by_label = {lab: [c for c in cases if c["label"] == lab] for lab in BOTH}
    sample = []
    for lab in BOTH:
        sample += rng.sample(by_label[lab], min(n // 2, len(by_label[lab])))
    stats = {
        "pool_input": inp, "pool_cases": len(cases),
        "pool_by_label": {lab: len(v) for lab, v in by_label.items()},
        "pool_gold_longer": sum(c["gold_longer"] for c in cases),
        "sampled": len(sample), "seed": SEED,
    }
    return sample, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--t52-dir", type=Path, default=ROOT / "outputs/v2/g2_gliner_kaggle/g2_gliner/predictions")
    parser.add_argument("--t53-dir", type=Path, default=ROOT / "outputs/v2/g2_qwen_kaggle")
    parser.add_argument("--v1-dir", type=Path, default=ROOT / "outputs/public_test_120_eval")
    parser.add_argument("--pap-gold-dir", type=Path, default=ROOT / "outputs/v2/benchmarks")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/v2/t54_g2_official")
    parser.add_argument("--eval-inputs-dir", type=Path, default=ROOT / "outputs/v2/g2_eval_inputs")
    args = parser.parse_args(argv)

    store = Store(args)
    result = {
        "task": "T54",
        "lock_version": store.lock["version"],
        "scorer": "legalner_zero.v2.score_extended (exact + span-IoU>=0.5)",
        "bootstrap": {"n_resamples": N_BOOT, "seed": SEED, "confidence": 0.95, "method": "percentile, segment resampling"},
        "long_span_rule": f"gold entity with more than {LONG_SPAN_TOKENS} GLiNER tokens (regex {GLINER_TOKEN_RE.pattern})",
        "sections": score_sections(store),
        "paired": paired(store, PAIRS),
        "context_ablation_m1_full": ablation(store),
        "long_spans_gt12": long_spans(store),
    }
    sample, stats = boundary_audit(store)
    result["pap_boundary_audit"] = stats

    # Cross-check: the v1 baseline must reproduce 0.341 (A) and 0.364 (B) exact micro F1 on test120.
    sec = result["sections"]["tier_a_test120"]["systems"]
    for name, want in (("B0-v1-A", 0.341), ("B0-v1-B", 0.364)):
        got = sec[name]["score"]["micro"]["exact"]["f1"]
        ok = round(got, 3) == want
        store.log.append(f"{name} exact micro F1 {got:.4f} vs v1 report {want}: {'OK' if ok else 'MISMATCH'}")
        if not ok:
            store.errors.append(f"{name} does not reproduce {want}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    result["prediction_files_sha256"] = dict(sorted(store.pred_files.items()))
    store.log.append(f"prediction files hashed: {len(store.pred_files)}")
    result["check"] = {"errors": store.errors, "n_errors": len(store.errors)}
    (args.out_dir / "g2_official_scores.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "pap_boundary_audit_20.jsonl").open("w", encoding="utf-8") as f:
        for row in sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log = store.log + [f"ERROR: {e}" for e in store.errors] + [f"errors: {len(store.errors)}"]
    (args.out_dir / "check_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))
    return 1 if store.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
