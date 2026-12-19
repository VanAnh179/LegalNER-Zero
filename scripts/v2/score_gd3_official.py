"""T65: official Gate 3 (EA-MT) scoring of the five MT settings, with paired bootstrap.

Suites and settings (hypotheses are read, never regenerated):
  vlsp_test120     MT-0..MT-4 on the 120 locked public-test segments (T63, V.Anh)
  vlsp_9docs       MT-0, MT-2..MT-4 on all 1403 segments of the 9 public-test documents:
                   MT-0 = official HY-MT2 A1 batch8 trace; MT-2..4 = T63 Bat_dong_san (5 docs) + T64 Thu_tuc_to_tung (4)
  pap_ner_mt_200   MT-0, MT-2..MT-4 on the 200 PAP_NER sentences (T64; MT-0 generated with the HY default prompt)

Metrics per suite and setting:
  M-ETA            on the bilingual-label entities that carry en_refs (T57: both, vi2en, relinked, known_pair);
                   m_eta over all such entities (primary), m_eta_units over the clean reference units only
  EPR code / name  on the gold entities (test120 gold, PAP gold) and on the M1 entities the pipeline was given
                   (T63 convention); names by locate-and-verify (glossary shortcut + M1 locator + LaBSE, T50),
                   glossary-only kept alongside for comparison with T63; acronym rule (T57) on
  DECR             strict / resolved, descriptive only (no bootstrap)
  COMET            Unbabel/wmt22-comet-da on clean reference units (VLSP only: segments exactly covered by
                   human-aligned beads, T57 build_vlsp_eamt_refs.py)
  SacreBLEU, chrF++ corpus scores on the same units
  EA-MT score      harmonic mean of M-ETA and COMET, both on the clean reference units
  COMET-QE         Unbabel/wmt22-cometkiwi-da, or the LaBSE cosine fallback when that model is gated (PAP)
Paired bootstrap, 2000 resamples (seed 20261215): units for M-ETA(units) / COMET / BLEU / chrF++ / EA-MT, segments for
M-ETA, EPR and QE. p = share of resamples where B is not better than A.

GPU work (COMET, QE, the name locator) runs once on Kaggle (submit_kaggle_gd3_gpu.py) from the plan written by
`plan`; `score` reads those caches, so the official numbers can be recomputed on CPU.

  python scripts/v2/score_gd3_official.py plan  --out-dir outputs/v2/t65_gd3_official
  python scripts/v2/score_gd3_official.py score --out-dir outputs/v2/t65_gd3_official --gpu-dir <kernel output>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from legalner_zero.v2.eamt_eval import (  # noqa: E402
    TermMemory, decr, entity_preserved, evaluate, harmonic_mean, locate_names, m_eta, prepare_records,
)

SEED = 20261215
N_BOOT = 2000
SLUG = {"MT-0": "mt0_baseline", "MT-1": "mt1_v1_greedy", "MT-2": "mt2_v2_greedy", "MT-3": "mt3_v2_mbr",
        "MT-4": "mt4_v2_doc_mbr"}
VA = ROOT / "Task của V.Anh/ban_giao_T62_T63_eamt_v2_vlsp_p1/t63_eamt_kaggle/v2_eamt"
O = ROOT / "outputs/v2"
COMPARE = [("MT-0", "MT-1"), ("MT-0", "MT-2"), ("MT-0", "MT-3"), ("MT-0", "MT-4"), ("MT-1", "MT-2"),
           ("MT-2", "MT-3"), ("MT-3", "MT-4")]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def key(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


class Inputs:
    """Reads every input once, records its hash and checks the suites are consistent."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.files: dict[str, str] = {}
        self.log: list[str] = []
        self.errors: list[str] = []

    def read(self, path: Path) -> list[dict]:
        if not path.exists():
            self.errors.append(f"missing input: {rel(path)}")
            return []
        self.files[rel(path)] = sha256(path)
        return read_jsonl(path)

    def check(self, ok: bool, message: str) -> None:
        self.log.append(f"{'OK  ' if ok else 'FAIL'} {message}")
        if not ok:
            self.errors.append(message)

    def check_sums(self, folder: Path) -> None:
        sums = folder / "SHA256SUMS.txt"
        if not sums.exists():
            self.check(False, f"{rel(folder)}: SHA256SUMS.txt missing")
            return
        bad = []
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            path = folder / name.strip().lstrip("*")
            if not path.exists() or sha256(path) != digest:
                bad.append(name)
        self.check(not bad, f"{rel(folder)}: SHA256SUMS.txt {'all match' if not bad else 'mismatch ' + str(bad[:3])}")


def hyps_from(rows: list[dict], field: str = "hyp") -> dict[str, str]:
    return {r["segment_id"]: r[field] for r in rows}


def with_text(rows: list[dict], src: dict[str, str]) -> dict[str, list[dict]]:
    out = {}
    for r in rows:
        text = src[r["segment_id"]]
        out[r["segment_id"]] = [{"start": e["start"], "end": e["end"], "label": e["label"],
                                 "text": text[e["start"]:e["end"]]} for e in r.get("entities", [])]
    return out


def load_suites(inp: Inputs) -> dict:
    a = inp.args
    base_rows = inp.read(a.mt0_1403)
    mt0_1403 = hyps_from(base_rows, "hy_mt2_en")
    src_1403 = {r["segment_id"]: r["text"] for r in base_rows}
    refs_rows = inp.read(a.refs)
    units = inp.read(a.units)
    beads = {r["segment_id"]: [e for e in r["entities"] if e["en_refs"]] for r in refs_rows}
    doc_1403 = {r["segment_id"]: r["doc_id"] for r in refs_rows}
    inp.check(set(src_1403) == set(doc_1403) and len(src_1403) == 1403, "1403 MT-0 and T57 refs cover the same 1403 segments")
    inp.check(all(src_1403[r["segment_id"]] == r["src"] for r in refs_rows), "T57 refs source text = 1403 source text")

    suites: dict[str, dict] = {}

    # ---- test120 (T63)
    t120 = {}
    for cfg in ("MT-0", "MT-1", "MT-2", "MT-3", "MT-4"):
        t120[cfg] = inp.read(a.t63_dir / "test120" / f"{SLUG[cfg]}.jsonl")
    ids120 = [r["segment_id"] for r in t120["MT-0"]]
    gold120 = {r["segment_id"]: r for r in inp.read(a.test120_gold)}
    inp.check(set(gold120) == set(ids120), "test120 gold covers the 120 MT segments")
    suites["vlsp_test120"] = {
        "segments": ids120, "configs": {c: hyps_from(rows) for c, rows in t120.items()},
        "src": {s: src_1403[s] for s in ids120}, "doc": {s: doc_1403[s] for s in ids120},
        "entity_sets": {"gold": with_text(gold120.values(), src_1403),
                        "m1_full": with_text(t120["MT-2"], src_1403)},
        "primary_set": "gold", "beads": {s: beads[s] for s in ids120}, "units": True, "qe": False,
    }
    inp.check(all(r["src"] == src_1403[r["segment_id"]] for rows in t120.values() for r in rows),
              "test120 hypothesis files carry the same source text as the 1403 file")
    same = sum(suites["vlsp_test120"]["configs"]["MT-0"][s] == mt0_1403[s] for s in ids120)
    inp.check(same == 120, f"test120 MT-0 = official batch8 MT-0 on {same}/120 segments")

    # ---- 9 documents: Bat_dong_san from T63, Thu_tuc_to_tung from T64
    bds = {c: inp.read(a.t63_dir / "bat_dong_san_5docs" / f"{SLUG[c]}.jsonl") for c in ("MT-0", "MT-2", "MT-3", "MT-4")}
    ttt = {c: inp.read(a.t64_dir / a.t64_vlsp_suite / f"{SLUG[c]}.jsonl") for c in ("MT-0", "MT-2", "MT-3", "MT-4")}
    inp.check_sums(a.t63_dir / "bat_dong_san_5docs")
    inp.check_sums(a.t64_dir / a.t64_vlsp_suite)
    ids1403 = [r["segment_id"] for r in base_rows]
    cfg9 = {"MT-0": dict(mt0_1403)}
    for c in ("MT-2", "MT-3", "MT-4"):
        cfg9[c] = {**hyps_from(bds[c]), **hyps_from(ttt[c])}
    for c in ("MT-0",):
        for name, rows in (("T63 Bat_dong_san", bds[c]), ("T64 Thu_tuc_to_tung", ttt[c])):
            same = sum(r["hyp"] == mt0_1403[r["segment_id"]] for r in rows)
            inp.check(same == len(rows) and rows != [], f"{name} MT-0 = official batch8 MT-0 on {same}/{len(rows)} segments")
    m1_rows = inp.read(a.m1_1403)
    ents9 = with_text(m1_rows, src_1403)
    hint9 = {**with_text(bds["MT-2"], src_1403), **with_text(ttt["MT-2"], src_1403)}
    inp.check(all(sorted((e["start"], e["end"], e["label"]) for e in ents9[s]) ==
                  sorted((e["start"], e["end"], e["label"]) for e in hint9.get(s, [])) for s in ids1403),
              "M1-full entities of the 1403 file = entities the MT-2 pipeline received")
    suites["vlsp_9docs"] = {
        "segments": ids1403, "configs": cfg9, "src": src_1403, "doc": doc_1403,
        "entity_sets": {"m1_full": ents9}, "primary_set": "m1_full", "beads": beads, "units": True, "qe": False,
    }

    # ---- PAP_NER mt_200 (T64)
    pap = {c: inp.read(a.t64_dir / a.t64_pap_suite / f"{SLUG[c]}.jsonl") for c in ("MT-0", "MT-2", "MT-3", "MT-4")}
    inp.check_sums(a.t64_dir / a.t64_pap_suite)
    pap_gold = inp.read(a.pap_gold)
    ids_pap = [r["segment_id"] for r in pap_gold]
    src_pap = {r["segment_id"]: r["text"] for r in pap_gold}
    doc_pap = {s: s.split(":")[0] for s in ids_pap}
    inp.check(all(r["src"] == src_pap.get(r["segment_id"]) for rows in pap.values() for r in rows),
              "PAP hypothesis files carry the gold source text")
    suites["pap_ner_mt_200"] = {
        "segments": ids_pap, "configs": {c: hyps_from(rows) for c, rows in pap.items()}, "src": src_pap,
        "doc": doc_pap,
        "entity_sets": {"gold": with_text(pap_gold, src_pap), "m1_case_aug": with_text(pap["MT-2"], src_pap)},
        "primary_set": "gold", "beads": {}, "units": False, "qe": True,
    }

    for name, s in suites.items():
        for cfg, hyps in s["configs"].items():
            ok = set(hyps) == set(s["segments"])
            inp.check(ok, f"{name} {cfg}: {len(hyps)} hypotheses for {len(s['segments'])} segments")
            empty = [k for k, v in hyps.items() if not str(v).strip()]
            inp.log.append(f"info {name} {cfg}: {len(empty)} empty hypotheses")
    # reference units: VLSP only. A unit outside test120 keeps the official MT-0 for its other segments.
    # only clean units (T57: beads cover the segments and back, 1-1 or joined drift pair, bead score >= 0.6)
    all_units = [{"unit_id": u["unit_id"], "segment_ids": u["segment_ids"], "src": u["src"], "ref": u["ref"]}
                 for u in units if u.get("clean")]
    inp.check(len(all_units) > 0 and all("clean" in u for u in units),
              f"T57 reference units carry the clean flag: {len(all_units)}/{len(units)} clean")
    for name in ("vlsp_test120", "vlsp_9docs"):
        segs = set(suites[name]["segments"])
        chosen = [u for u in all_units if segs & set(u["segment_ids"])]
        filled = sum(1 for u in chosen for x in u["segment_ids"] if x not in segs)
        suites[name]["units"] = chosen
        suites[name]["unit_fill"] = mt0_1403
        inp.log.append(f"info {name}: {len(chosen)} reference units, {filled} unit segments outside the suite keep MT-0")
    return suites


def unit_hyp(suite: dict, cfg: str, unit: dict) -> str:
    hyps = suite["configs"][cfg]
    return " ".join(hyps.get(s, suite["unit_fill"][s]) for s in unit["segment_ids"]).strip()


def records_for(suite: dict, cfg: str, ents: dict[str, list[dict]]) -> list[dict]:
    rows = [{"segment_id": s, "doc_id": suite["doc"][s], "src": suite["src"][s], "hyp": suite["configs"][cfg][s],
             "entities": [dict(e) for e in ents.get(s, [])]} for s in suite["segments"]]
    return prepare_records(rows)


def contrast_for(suite: dict, glossary_rows: list[dict]) -> list[tuple[str, str]]:
    pairs = {(e["text"], e["label"]) for es in suite["entity_sets"].values() for v in es.values() for e in v}
    pairs |= {(p["vi"], p["label"]) for p in glossary_rows}
    return sorted(pairs)


def name_asks(records: list[dict], memory: TermMemory) -> list[tuple[str, str, str]]:
    asks: list[tuple[str, str, str]] = []

    def record(items):
        asks.extend(items)
        return [{"status": "pending"} for _ in items]

    locate_names([{**r, "entities": [dict(e) for e in r["entities"]]} for r in records], memory, record)
    return asks


# ---------------------------------------------------------------- plan


def plan(args: argparse.Namespace) -> int:
    inp = Inputs(args)
    suites = load_suites(inp)
    glossary_rows = inp.read(args.glossary)
    memory = TermMemory.from_rows(glossary_rows, acronym_rule=True)
    comet_items: dict[str, dict] = {}
    locate: dict[str, dict] = {}
    for name, suite in suites.items():
        asks: dict[str, list] = {}
        for cfg in suite["configs"]:
            for ents in suite["entity_sets"].values():
                for vi, label, hyp in name_asks(records_for(suite, cfg, ents), memory):
                    asks.setdefault(key(name, vi, label, hyp), [vi, label, hyp])
            for unit in suite["units"] or []:
                mt = unit_hyp(suite, cfg, unit)
                comet_items.setdefault(key(unit["src"], mt, unit["ref"]),
                                       {"src": unit["src"], "mt": mt, "ref": unit["ref"]})
            if suite["qe"]:
                for s in suite["segments"]:
                    item = comet_items.setdefault(key(suite["src"][s], suite["configs"][cfg][s], ""),
                                                  {"src": suite["src"][s], "mt": suite["configs"][cfg][s]})
                    item["qe"] = True
        locate[name] = {"contrast": contrast_for(suite, glossary_rows),
                        "asks": [[k, *v] for k, v in sorted(asks.items())]}
        inp.log.append(f"plan {name}: {len(asks)} name entities to locate")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    payload = {"comet": [{"id": k, **v} for k, v in sorted(comet_items.items())], "locate": locate,
               "m1_zip_sha256": args.m1_zip_sha256, "ner_threshold": args.ner_threshold, "labse": args.labse}
    (out / "gd3_gpu_plan.json").write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    inp.log.append(f"plan: {len(payload['comet'])} COMET items ({sum(1 for i in payload['comet'] if i.get('ref'))} "
                   f"with ref, {sum(1 for i in payload['comet'] if i.get('qe'))} QE)")
    print("\n".join(inp.log + [f"ERROR: {e}" for e in inp.errors]))
    return 1 if inp.errors else 0


# ---------------------------------------------------------------- score


class Boot:
    def __init__(self, n: int, seed: int):
        self.idx = np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n)) if n else np.zeros((N_BOOT, 0), int)

    def sums(self, values: np.ndarray) -> np.ndarray:
        return values[self.idx].sum(axis=1)


def ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def ci(values: np.ndarray) -> dict:
    v = values[~np.isnan(values)]
    if not len(v):
        return {"low": None, "high": None}
    return {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5))}


def delta_summary(a: np.ndarray, b: np.ndarray, point_a, point_b) -> dict:
    d = b - a
    ok = ~np.isnan(d)
    return {"A": point_a, "B": point_b, "B_minus_A": None if point_a is None or point_b is None else point_b - point_a,
            "B_minus_A_ci95": ci(d), "p_B_not_better": float(np.mean(d[ok] <= 0)) if ok.any() else None,
            "resamples_used": int(ok.sum())}


def score(args: argparse.Namespace) -> int:
    from sacrebleu.metrics import BLEU, CHRF

    inp = Inputs(args)
    suites = load_suites(inp)
    glossary_rows = inp.read(args.glossary)
    memory = TermMemory.from_rows(glossary_rows, acronym_rule=True)
    plan_path = args.out_dir / "gd3_gpu_plan.json"
    plan_payload = json.loads(plan_path.read_text(encoding="utf-8"))
    inp.files[rel(plan_path)] = sha256(plan_path)
    comet = {r["id"]: r for r in inp.read(args.gpu_dir / "comet_scores.jsonl")}
    located = {r["id"]: r for r in inp.read(args.gpu_dir / "locate_results.jsonl")}
    status = json.loads((args.gpu_dir / "gd3_gpu_status.json").read_text(encoding="utf-8"))
    inp.check(status.get("state") == "completed", f"GPU kernel state {status.get('state')}")
    inp.check(status.get("m1_zip_sha256_ok") is True, "GPU kernel unpacked the locked M1-full checkpoint")
    want_c = {i["id"] for i in plan_payload["comet"]}
    want_l = {a[0] for s in plan_payload["locate"].values() for a in s["asks"]}
    inp.check(want_c <= set(comet), f"COMET cache covers {len(want_c & set(comet))}/{len(want_c)} planned items")
    inp.check(want_l <= set(located), f"locator cache covers {len(want_l & set(located))}/{len(want_l)} planned asks")
    qe_kind = status.get("qe_kind")
    bleu, chrf = BLEU(), CHRF(word_order=2)
    for metric in (bleu, chrf):  # one reference per unit; sets the signature's nrefs
        metric.corpus_score(["a"], [["a"]])

    result = {"task": "T65", "bootstrap": {"n_resamples": N_BOOT, "seed": SEED, "confidence": 0.95,
                                           "method": "percentile; units for M-ETA(units)/COMET/BLEU/chrF++/EA-MT, "
                                                     "segments for M-ETA/EPR/QE"},
              "models": {"comet": status.get("ref_model"), "qe": qe_kind, "qe_errors": status.get("errors", []),
                         "name_locator": "M1-full (locked zip) + LaBSE, threshold "
                                         f"{plan_payload['ner_threshold']}", "gpu": status.get("gpu"),
                         "unbabel_comet": status.get("unbabel_comet")},
              "sacrebleu": {"bleu": bleu.get_signature().format(), "chrf++": chrf.get_signature().format()},
              "term_memory": {"file": rel(args.glossary), "entries": len(memory), "acronym_rule": True},
              "suites": {}, "paired": {}}

    for name, suite in suites.items():
        contrast_lookup = {a[0]: a for a in plan_payload["locate"][name]["asks"]}

        def locator(items, _name=name):
            out = []
            for vi, label, hyp in items:
                k = key(_name, vi, label, hyp)
                if k not in located or k not in contrast_lookup:
                    inp.errors.append(f"{_name}: no locator result for {vi!r}")
                    out.append({"status": "missing"})
                else:
                    out.append(located[k])
            return out

        seg_boot = Boot(len(suite["segments"]), SEED)
        units = suite["units"] or []
        unit_boot = Boot(len(units), SEED)
        sres: dict = {"segments": len(suite["segments"]), "documents": len(set(suite["doc"][s] for s in suite["segments"])),
                      "reference_units": len(units), "primary_entity_set": suite["primary_set"],
                      "entity_sets": {k: sum(len(v) for v in es.values()) for k, es in suite["entity_sets"].items()},
                      "configs": {}}
        arrays: dict[str, dict] = {}
        for cfg in suite["configs"]:
            res: dict = {}
            arr: dict = {}
            # EPR / DECR per entity set
            for set_name, ents in suite["entity_sets"].items():
                recs = records_for(suite, cfg, ents)
                loc_recs = [{**r, "entities": [dict(e) for e in r["entities"]]} for r in recs]
                locate_names(loc_recs, memory, locator)
                rep = evaluate(loc_recs, memory)  # entities already carry the locator answer
                gl = evaluate(recs, memory)
                res[f"epr_{set_name}"] = {
                    "code": rep["epr"].get("kind:code"), "name_locate": rep["epr"].get("kind:name"),
                    "name_glossary_only": gl["epr"].get("kind:name"), "by_label": {
                        k.split(":", 1)[1]: v for k, v in rep["epr"].items() if k.startswith("label:")},
                    "by_source": {k.split(":", 1)[1]: v for k, v in rep["epr"].items() if k.startswith("source:")}}
                d = decr(loc_recs, memory)
                res[f"decr_{set_name}"] = {k: d[k] for k in ("strict", "resolved", "groups_evaluable",
                                                            "groups_resolved", "groups_consistent", "documents")}
                res[f"decr_{set_name}"]["inconsistent_examples"] = d["inconsistent_examples"][:5]
                for kind in ("code", "name"):
                    kept = np.zeros(len(recs))
                    chk = np.zeros(len(recs))
                    for i, r in enumerate(loc_recs):
                        for e in r["entities"]:
                            source, ok = entity_preserved(e, r["hyp"], memory)
                            if (source == "code") != (kind == "code") or ok is None:
                                continue
                            chk[i] += 1
                            kept[i] += ok
                    arr[f"epr_{kind}_{set_name}"] = (kept, chk)
            # M-ETA (bilingual-label entities with en_refs)
            if suite["beads"]:
                recs = records_for(suite, cfg, suite["beads"])
                res["m_eta"] = m_eta(recs)
                per = [m_eta([r]) for r in recs]
                arr["m_eta"] = (np.array([p["correct"] for p in per], float), np.array([p["evaluated"] for p in per], float))
            # QE
            if suite["qe"]:
                qs = np.array([comet[key(suite["src"][s], suite["configs"][cfg][s], "")]["qe"]
                               for s in suite["segments"]], float)
                res["qe"] = {"kind": qe_kind, "score": float(qs.mean()), "segments": len(qs)}
                arr["qe"] = (qs, np.ones(len(qs)))
            # reference units: COMET, BLEU, chrF++, M-ETA per unit, EA-MT
            if units:
                hyps = [unit_hyp(suite, cfg, u) for u in units]
                refs = [u["ref"] for u in units]
                cs = np.array([comet[key(u["src"], h, u["ref"])]["comet"] for u, h in zip(units, hyps)], float)
                b_stats = np.array(bleu._extract_corpus_statistics(hyps, [refs]), float)
                c_stats = np.array(chrf._extract_corpus_statistics(hyps, [refs]), float)
                segs = set(suite["segments"])
                hit = np.zeros(len(units))
                tot = np.zeros(len(units))
                beads_by_seg = suite["beads"]
                for i, u in enumerate(units):
                    sub = [s for s in u["segment_ids"] if s in segs]
                    mrep = m_eta(records_for({**suite, "segments": sub}, cfg, beads_by_seg)) if sub else None
                    if mrep:
                        hit[i], tot[i] = mrep["correct"], mrep["evaluated"]
                res["comet"] = {"model": status.get("ref_model"), "score": float(cs.mean()), "units": len(units)}
                res["bleu"] = float(bleu._compute_score_from_stats(list(b_stats.sum(0))).score)
                res["chrf++"] = float(chrf._compute_score_from_stats(list(c_stats.sum(0))).score)
                res["m_eta_units"] = {"score": hit.sum() / tot.sum() if tot.sum() else None,
                                      "correct": int(hit.sum()), "evaluated": int(tot.sum())}
                # EA-MT on the same clean units as COMET
                res["ea_mt_score"] = harmonic_mean(res["m_eta_units"]["score"], res["comet"]["score"])
                arr.update({"comet": (cs, np.ones(len(cs))), "m_eta_units": (hit, tot), "bleu_stats": b_stats,
                            "chrf_stats": c_stats})
            arrays[cfg] = arr
            sres["configs"][cfg] = res

        # resampled values per setting (same draws for every setting: paired)
        def resampled(cfg: str, metric: str) -> np.ndarray | None:
            arr = arrays[cfg]
            if metric in ("bleu", "chrf++"):
                stats = arr.get("bleu_stats" if metric == "bleu" else "chrf_stats")
                if stats is None:
                    return None
                m = bleu if metric == "bleu" else chrf
                summed = stats[unit_boot.idx].sum(axis=1)
                return np.array([m._compute_score_from_stats(list(row)).score for row in summed])
            if metric == "ea_mt":
                if "comet" not in arr or "m_eta_units" not in arr:
                    return None
                me = ratio(unit_boot.sums(arr["m_eta_units"][0]), unit_boot.sums(arr["m_eta_units"][1]))
                co = unit_boot.sums(arr["comet"][0]) / len(arr["comet"][0])
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.where(me + co > 0, 2 * me * co / (me + co), 0.0)
            if metric not in arr:
                return None
            num, den = arr[metric]
            boot = unit_boot if metric in ("comet", "m_eta_units") else seg_boot
            return ratio(boot.sums(num), boot.sums(den))

        metrics = ["m_eta", "m_eta_units", "comet", "bleu", "chrf++", "ea_mt", "qe"] + [
            f"epr_{k}_{s}" for s in suite["entity_sets"] for k in ("code", "name")]
        cache = {(c, m): resampled(c, m) for c in suite["configs"] for m in metrics}

        def point(cfg: str, metric: str):
            r = sres["configs"][cfg]
            if metric == "m_eta":
                return r.get("m_eta", {}).get("score")
            if metric == "m_eta_units":
                return r.get("m_eta_units", {}).get("score")
            if metric == "comet":
                return r.get("comet", {}).get("score")
            if metric in ("bleu", "chrf++"):
                return r.get(metric)
            if metric == "ea_mt":
                return r.get("ea_mt_score")
            if metric == "qe":
                return r.get("qe", {}).get("score")
            kind, set_name = metric.split("_", 2)[1], metric.split("_", 2)[2]
            e = r[f"epr_{set_name}"]["code" if kind == "code" else "name_locate"]
            return None if e is None else e["score"]

        for cfg in suite["configs"]:
            sres["configs"][cfg]["ci95"] = {m: ci(cache[(cfg, m)]) for m in metrics if cache[(cfg, m)] is not None}
        pairs = {}
        for a, b in COMPARE:
            if a not in suite["configs"] or b not in suite["configs"]:
                continue
            pairs[f"{b} vs {a}"] = {m: delta_summary(cache[(a, m)], cache[(b, m)], point(a, m), point(b, m))
                                    for m in metrics if cache[(a, m)] is not None and cache[(b, m)] is not None}
        result["paired"][name] = pairs
        result["suites"][name] = sres
        inp.log.append(f"scored {name}: {len(suite['configs'])} settings, {len(pairs)} paired comparisons")

    result["input_files_sha256"] = dict(sorted(inp.files.items()))
    result["check"] = {"errors": inp.errors, "n_errors": len(inp.errors)}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "gd3_official_scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                                  encoding="utf-8")
    log = inp.log + [f"input files hashed: {len(inp.files)}"] + [f"ERROR: {e}" for e in inp.errors] + [
        f"errors: {len(inp.errors)}"]
    (out / "check_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))
    return 1 if inp.errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("plan", "score"))
    parser.add_argument("--t63-dir", type=Path, default=VA)
    parser.add_argument("--t64-dir", type=Path, default=O / "t64_eamt_kaggle/v2_eamt")
    parser.add_argument("--t64-vlsp-suite", default="thu_tuc_to_tung_4docs")
    parser.add_argument("--t64-pap-suite", default="pap_ner_mt_200")
    parser.add_argument("--mt0-1403", type=Path,
                        default=O / "vlsp_public_test_1403_hymt2_baseline/vlsp_public_test_1403_hymt2_baseline.jsonl")
    parser.add_argument("--m1-1403", type=Path, default=O / "t61_vlsp_doc_entity_table/M1-full__vlsp_public_test_1403.jsonl")
    parser.add_argument("--refs", type=Path, default=O / "t57_eamt_refs/vlsp_1403_eamt_refs.jsonl")
    parser.add_argument("--units", type=Path, default=O / "t57_eamt_refs/vlsp_ref_units.jsonl")
    parser.add_argument("--test120-gold", type=Path, default=ROOT / "data/annotations/test120_reviewed_labels.jsonl")
    parser.add_argument("--pap-gold", type=Path, default=ROOT / "task của Trang/pap_ner_mt_200.jsonl")
    parser.add_argument("--glossary", type=Path, default=O / "t50_glossary_eamt/dynamic_glossary_clean.jsonl")
    parser.add_argument("--m1-zip-sha256", default="e09dacc4a82e9c8ec3a15f3ec086caead8817558a6391d1a3ad9db7b3719c6c4")
    parser.add_argument("--ner-threshold", type=float, default=0.1)
    parser.add_argument("--labse", default="sentence-transformers/LaBSE")
    parser.add_argument("--gpu-dir", type=Path, default=O / "t65_gd3_official/gpu")
    parser.add_argument("--out-dir", type=Path, default=O / "t65_gd3_official")
    args = parser.parse_args(argv)
    return plan(args) if args.command == "plan" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
