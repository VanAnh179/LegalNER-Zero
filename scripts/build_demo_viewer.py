#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh demo_viewer.html (1 tệp, chạy offline) từ gói T29 legalner_zero_bundle_20261202.zip.

- Chỉ dùng thư viện chuẩn Python và bộ chấm T07 của dự án (src/legalner_zero/score.py).
- Chỉ ĐỌC gói zip (không giải nén, không ghi vào gói, không đụng Git).
- Trước khi ghi HTML, script đối chiếu:
    * mã băm ZIP với bản đã khóa (Mục 7) và SHA256SUMS.txt của gói,
    * scores.json với điểm chấm lại bằng score.py từ eval/gold_*.jsonl và eval/pred_*.jsonl,
    * tong_hop.json với bảng chấm T25 (bang_cham_20_doan.csv, bang_cham_thuc_the.csv) và nhật ký T24.
  Có bất kỳ chỗ lệch nào thì dừng với mã lỗi 1 và KHÔNG ghi HTML.
  Các phép đối chiếu chỉ chạy lúc sinh trang; trang chỉ ghi lại số phép đã khớp.

Cách dùng (từ thư mục gốc, đã cài `-e .` hoặc đặt PYTHONPATH=src):
    python scripts/build_demo_viewer.py duong_dan/legalner_zero_bundle_20261202.zip
    python scripts/build_demo_viewer.py duong_dan/legalner_zero_bundle_20261202.zip -o outputs/demo_viewer/demo_viewer.html
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import sys
import zipfile

from legalner_zero import score as t07

ROOT = "legalner_zero_bundle_20261202/"
# Mã băm của gói T29 đã khóa (Mục 7). Nếu gói được đóng lại, cập nhật giá trị này rồi sinh lại.
EXPECTED_ZIP_SHA256 = "1b2474cbbfde9d9e8da0eee27884036785d559eff809c0844015e7e24b02f8e9"
DOMAINS = ["Bat_dong_san", "Thu_tuc_to_tung"]
LABELS = ["CO_QUAN", "VAN_BAN"]
# Bốn ví dụ tiêu biểu (T25 mục 3): (segment_id, nhãn hiển thị, đánh giá T25 mong đợi).
# Mô tả hiển thị lấy nguyên cột nhan_xet của bảng chấm T25, không gõ tay.
EXAMPLES = [
    ("Bat_dong_san/155:SEG_000010", "Sửa tốt", "dung"),
    ("Bat_dong_san/73:SEG_000028", "Nhận nhầm", "nhan_nham"),
    ("Bat_dong_san/93:SEG_000114", "Loại nhầm", "loai_nham"),
    ("Bat_dong_san/73:SEG_000012", "Giới hạn của NER", "bo_lo"),
]


class Bundle:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.blob = f.read()
        self.sha256 = hashlib.sha256(self.blob).hexdigest()
        self.zip = zipfile.ZipFile(io.BytesIO(self.blob))

    def raw(self, name):
        return self.zip.read(ROOT + name)

    def text(self, name):
        return self.raw(name).decode("utf-8-sig")

    def json(self, name):
        return json.loads(self.text(name))

    def jsonl(self, name):
        return [json.loads(l) for l in self.text(name).splitlines() if l.strip()]

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.text(name))))


class Checks:
    def __init__(self):
        self.items = []

    def add(self, group, name, expected, actual, ok=None):
        if ok is None:
            ok = expected == actual
        self.items.append({"group": group, "name": name, "expected": expected,
                           "actual": actual, "ok": bool(ok)})
        return ok

    @property
    def failed(self):
        return [c for c in self.items if not c["ok"]]


def score(gold_rows, pred_rows):
    """Chấm bằng bộ chấm T07 (score.py), thêm cột gold và dòng micro như scores.json."""
    def spans(rows):
        return {r["segment_id"]: {(e["start"], e["end"], e["label"]) for e in r["entities"]} for r in rows}
    gold, pred = spans(gold_rows), spans(pred_rows)
    out = t07.score(gold, pred)
    tot = collections.Counter()
    for lab in LABELS:
        out[lab]["gold"] = sum(1 for g in gold.values() for x in g if x[2] == lab)
        tot.update({k: out[lab][k] for k in ("tp", "fp", "fn", "gold")})
    tp, fp, fn = tot["tp"], tot["fp"], tot["fn"]
    out["micro"] = {"tp": tp, "fp": fp, "fn": fn, "gold": tot["gold"],
                    "precision": t07.ratio(tp, tp + fp), "recall": t07.ratio(tp, tp + fn),
                    "f1": t07.ratio(2 * tp, 2 * tp + fp + fn)}
    return out


def same_number(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) < 1e-12
    return a == b


def build(bundle):
    ck = Checks()
    B = bundle

    # ---------- 0. Toàn vẹn gói ----------
    sums = {}
    for line in B.text("SHA256SUMS.txt").splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            sums[name.strip().lstrip("*")] = h
    bad = [n for n, h in sums.items() if hashlib.sha256(B.raw(n)).hexdigest() != h]
    ck.add("Toàn vẹn gói", "SHA-256 của ZIP khớp bản đã khóa ở Mục 7", EXPECTED_ZIP_SHA256, B.sha256)
    ck.add("Toàn vẹn gói", "Số tệp trong SHA256SUMS.txt có mã băm khớp",
           len(sums), len(sums) - len(bad))

    # ---------- 1. NER A vs B ----------
    scores_json = B.json("02_ab_public_test_120/eval/scores.json")
    run_ab = B.json("02_ab_public_test_120/run_summary.json")
    ev = "02_ab_public_test_120/eval/"
    for sysname in ["A", "B"]:
        for dom in DOMAINS + ["all"]:
            gold = B.jsonl(ev + "gold_%s.jsonl" % dom)
            pred = B.jsonl(ev + "pred_%s_%s.jsonl" % (sysname, dom))
            mine = score(gold, pred)
            ref = scores_json["scores"]["%s|%s" % (sysname, dom)]
            for lab in LABELS + ["micro"]:
                mism = [k for k in ref[lab] if not same_number(ref[lab][k], mine[lab][k])]
                ck.add("scores.json", "%s | %s | %s: TP/FP/FN/gold/P/R/F1 tính lại" % (sysname, dom, lab),
                       "khớp", "khớp" if not mism else "lệch " + ",".join(mism))

    samples = B.jsonl("01_annotations_and_guidelines/test_sample_120.jsonl")
    gold_all = {r["segment_id"]: r["entities"] for r in B.jsonl(ev + "gold_all.jsonl")}
    reviewed = {r["segment_id"]: r["entities"] for r in
                B.jsonl("01_annotations_and_guidelines/test120_reviewed_labels.jsonl")}
    ck.add("Nhãn chuẩn", "gold_all.jsonl trùng test120_reviewed_labels.jsonl", True, gold_all == reviewed)
    ck.add("Nhãn chuẩn", "SHA-256 nhãn chuẩn khớp scores.json",
           scores_json["gold"]["sha256"],
           hashlib.sha256(B.raw("01_annotations_and_guidelines/test120_reviewed_labels.jsonl")).hexdigest())

    pa = {r["segment_id"]: r for r in B.jsonl("02_ab_public_test_120/predictions_a.jsonl")}
    pb = {r["segment_id"]: r for r in B.jsonl("02_ab_public_test_120/predictions_b.jsonl")}
    eva = {r["segment_id"]: r["entities"] for r in B.jsonl(ev + "pred_A_all.jsonl")}
    evb = {r["segment_id"]: r["entities"] for r in B.jsonl(ev + "pred_B_all.jsonl")}
    audit = {r["segment_id"]: r for r in B.jsonl("02_ab_public_test_120/context_audit.jsonl")}

    def triples(ents):
        return sorted((e["start"], e["end"], e["label"]) for e in ents)

    mism_a = sum(triples(pa[s]["entities"]) != triples(eva[s]) for s in eva)
    mism_b = sum(triples(pb[s]["entities"]) != triples(evb[s]) for s in evb)
    ck.add("Dự đoán", "predictions_a.jsonl trùng eval/pred_A_all.jsonl (số đoạn lệch)", 0, mism_a)
    ck.add("Dự đoán", "predictions_b.jsonl trùng eval/pred_B_all.jsonl (số đoạn lệch)", 0, mism_b)
    ck.add("Dự đoán", "Số thực thể A khớp run_summary", run_ab["modes"]["A"]["entity_count"],
           sum(len(v) for v in eva.values()))
    ck.add("Dự đoán", "Số thực thể B khớp run_summary", run_ab["modes"]["B"]["entity_count"],
           sum(len(v) for v in evb.values()))

    ner = []
    ctx_count = collections.Counter()
    span_text_bad = 0
    ctx_bad = 0
    for s in samples:
        sid = s["segment_id"]
        text = s["text"]
        a = audit[sid]
        # Ráp lại đầu vào B: tiêu đề, câu trước, đoạn đích, câu sau nối bằng "\n\n"
        parts = [x for x in [a["heading"], (a["before"] or {}).get("text")] if x]
        pre = sum(len(x) + 2 for x in parts)
        if a["target_window"] != [pre, pre + len(text)]:
            ctx_bad += 1
        full = "\n\n".join(parts + [text] + ([a["after"]["text"]] if a["after"] else []))
        for r in a["rejected"]:
            if full[r["start"]:r["end"]] != r["text"]:
                ctx_bad += 1
        dom = s["domain"]
        ctx_count[dom, "n"] += 1
        ctx_count[dom, "differs"] += bool(a["heading"] or a["before"] or a["after"])
        ctx_count[dom, "heading"] += bool(a["heading"])
        ctx_count[dom, "before"] += bool(a["before"])
        ctx_count[dom, "after"] += bool(a["after"])
        ctx_count[dom, "rejected"] += len(a["rejected"])

        def ents(rows, scored):
            idx = {(e["start"], e["end"], e["label"]): e.get("score") for e in scored}
            out = []
            for e in rows:
                out.append({"s": e["start"], "e": e["end"], "l": e["label"],
                            "p": idx.get((e["start"], e["end"], e["label"]))})
            return out

        for e in gold_all[sid] + eva[sid] + evb[sid]:
            if not (0 <= e["start"] < e["end"] <= len(text)):
                span_text_bad += 1
        for e in pa[sid]["entities"] + pb[sid]["entities"]:
            if text[e["start"]:e["end"]] != e["text"]:
                span_text_bad += 1
        ner.append({
            "id": sid, "dom": dom, "kind": s["kind"], "text": text,
            "g": ents(gold_all[sid], []),
            "a": ents(eva[sid], pa[sid]["entities"]),
            "b": ents(evb[sid], pb[sid]["entities"]),
            "ctx": {"heading": a["heading"], "before": a["before"], "after": a["after"],
                    "win": a["target_window"], "raw": a.get("raw_count"),
                    "rej": [{"s": r["start"], "e": r["end"], "l": r["label"], "t": r["text"],
                             "p": r.get("score"), "why": r.get("reason")} for r in a["rejected"]]},
        })
    ck.add("Ngữ cảnh B", "Offset đoạn đích và span bị loại ráp đúng (số chỗ lệch)", 0, ctx_bad)
    ck.add("Dự đoán", "Offset span hợp lệ, chữ khớp văn bản (số chỗ lệch)", 0, span_text_bad)
    ck.add("Dự đoán", "Số đoạn public test", 120, len(ner))
    for dom in DOMAINS:
        for k in ["n", "differs", "heading", "before", "after", "rejected"]:
            ck.add("Ngữ cảnh B", "b_context %s.%s tính lại từ context_audit.jsonl" % (dom, k),
                   scores_json["b_context"][dom][k], ctx_count[dom, k])
    mb = run_ab["modes"]["B"]
    for k_run, k_ctx in [("heading_count", "heading"), ("with_context_count", "differs"),
                         ("before_count", "before"), ("after_count", "after"),
                         ("rejected_count", "rejected")]:
        ck.add("Ngữ cảnh B", "run_summary B.%s = tổng hai miền trong scores.json" % k_run,
               mb[k_run], sum(scores_json["b_context"][d][k_ctx] for d in DOMAINS))
    ck.add("Thời gian", "timing A trong scores.json = run_summary",
           run_ab["modes"]["A"]["inference_seconds"], scores_json["timing"]["A"])
    ck.add("Thời gian", "timing B trong scores.json = run_summary",
           run_ab["modes"]["B"]["inference_seconds"], scores_json["timing"]["B"])

    # ---------- 2. Hy-MT2 T24-T25 ----------
    tong = B.json("04_demo_eval_t25/tong_hop.json")
    run24 = B.json("03_hymt2_demo_t24/run_summary.json")
    hints = B.jsonl("03_hymt2_demo_t24/hint_log.jsonl")
    pairs = {r["segment_id"]: r for r in B.jsonl("03_hymt2_demo_t24/retranslation_pairs_20.jsonl")}
    seg_rows = {r["segment_id"]: r for r in B.csv("04_demo_eval_t25/bang_cham_20_doan.csv")}
    ent_rows = collections.defaultdict(list)
    for r in B.csv("04_demo_eval_t25/bang_cham_thuc_the.csv"):
        ent_rows[r["segment_id"]].append(r)
    ids_t22 = [l.strip() for l in B.text("03_hymt2_demo_t24/inputs/t22_demo_20_ids.txt").splitlines() if l.strip()]

    ck.add("tong_hop.json", "so_doan", tong["so_doan"], len(hints))
    ck.add("tong_hop.json", "20 ID khớp danh sách T22", sorted(ids_t22), sorted(h["segment_id"] for h in hints))
    ck.add("tong_hop.json", "SHA-256 retranslation_pairs_20.jsonl",
           tong["dau_vao"]["retranslation_pairs_20_jsonl_sha256"],
           hashlib.sha256(B.raw("03_hymt2_demo_t24/retranslation_pairs_20.jsonl")).hexdigest())
    ck.add("tong_hop.json", "SHA-256 nhãn chuẩn 120 đoạn",
           tong["dau_vao"]["gold_test120_sha256"], scores_json["gold"]["sha256"])

    trig = [h for h in hints if h["attempts"] > 0]
    ck.add("tong_hop.json", "kich_hoat.tong (hint_log: attempts > 0)", tong["kich_hoat"]["tong"], len(trig))
    for d in DOMAINS:
        ck.add("tong_hop.json", "kich_hoat.%s" % d, tong["kich_hoat"][d], sum(h["domain"] == d for h in trig))
    ck.add("tong_hop.json", "kich_hoat (bảng chấm T25: kich_hoat = co)", tong["kich_hoat"]["tong"],
           sum(r["kich_hoat"] == "co" for r in seg_rows.values()))
    loi_ro_trig = sum(1 for h in trig if int(seg_rows[h["segment_id"]]["sai_ro_truoc"]) > 0)
    ck.add("tong_hop.json", "kich_hoat.co_loi_ro_o_thuc_the_goi_y", tong["kich_hoat"]["co_loi_ro_o_thuc_the_goi_y"], loi_ro_trig)
    ck.add("tong_hop.json", "kich_hoat.chi_chuan_hoa_hoac_doi_dien_dat",
           tong["kich_hoat"]["chi_chuan_hoa_hoac_doi_dien_dat"], len(trig) - loi_ro_trig)

    dec = collections.Counter(h["decision"] for h in hints)
    for k, v in tong["quyet_dinh_t24"].items():
        ck.add("tong_hop.json", "quyet_dinh_t24.%s (hint_log)" % k, v, dec[k])
        ck.add("tong_hop.json", "quyet_dinh_t24.%s (run_summary T24)" % k, v, run24["decisions"].get(k))
        ck.add("tong_hop.json", "quyet_dinh_t24.%s (bảng chấm T25)" % k, v,
               sum(r["quyet_dinh_t24"] == k for r in seg_rows.values()))
    dg = collections.Counter(r["danh_gia_quyet_dinh"] for r in seg_rows.values())
    for k, v in tong["danh_gia_quyet_dinh"].items():
        ck.add("tong_hop.json", "danh_gia_quyet_dinh.%s" % k, v, dg[k])
    dung_trig = sum(1 for h in trig if seg_rows[h["segment_id"]]["danh_gia_quyet_dinh"] == "dung")
    ck.add("tong_hop.json", "quyet_dinh_dung_tren_doan_kich_hoat",
           tong["quyet_dinh_dung_tren_doan_kich_hoat"], "%d/%d" % (dung_trig, len(trig)))

    cq = [r for rs in ent_rows.values() for r in rs if r["nhan"] == "CO_QUAN"]
    vb = [r for rs in ent_rows.values() for r in rs if r["nhan"] == "VAN_BAN"]
    ck.add("tong_hop.json", "co_quan_luot.tong", tong["co_quan_luot"]["tong"], len(cq))
    for k, v in tong["co_quan_luot"]["goc"].items():
        ck.add("tong_hop.json", "co_quan_luot.goc.%s" % k, v, sum(r["danh_gia_goc"] == k for r in cq))
    for k, v in tong["co_quan_luot"]["cuoi"].items():
        ck.add("tong_hop.json", "co_quan_luot.cuoi.%s" % k, v, sum(r["danh_gia_cuoi"] == k for r in cq))
    for k, v in tong["co_quan_luot"]["ket_qua"].items():
        ck.add("tong_hop.json", "co_quan_luot.ket_qua.%s" % k, v, sum(r["ket_qua"] == k for r in cq))
    ck.add("tong_hop.json", "co_quan_luot.tong = tổng cột co_quan_chuan (bảng 20 đoạn)",
           tong["co_quan_luot"]["tong"], sum(int(r["co_quan_chuan"]) for r in seg_rows.values()))
    ck.add("tong_hop.json", "co_quan_luot.ket_qua.sua_duoc = tổng cột sua_duoc",
           tong["co_quan_luot"]["ket_qua"]["sua_duoc"], sum(int(r["sua_duoc"]) for r in seg_rows.values()))

    loi_ro = [r for r in seg_rows.values() if int(r["sai_ro_truoc"]) > 0]
    ck.add("tong_hop.json", "doan_co_loi_ro.tong (sai_ro_truoc > 0)", tong["doan_co_loi_ro"]["tong"], len(loi_ro))
    ck.add("tong_hop.json", "doan_co_loi_ro.sua_het (van_sai = 0)", tong["doan_co_loi_ro"]["sua_het"],
           sum(int(r["van_sai"]) == 0 for r in loi_ro))
    ck.add("tong_hop.json", "doan_co_loi_ro.ids_van_sai", sorted(tong["doan_co_loi_ro"]["ids_van_sai"]),
           sorted(r["segment_id"] for r in loi_ro if int(r["van_sai"]) > 0))
    ck.add("tong_hop.json", "van_ban_luot.tong", tong["van_ban_luot"]["tong"], len(vb))
    ck.add("tong_hop.json", "van_ban_luot.ket_qua.giu_nguyen", tong["van_ban_luot"]["ket_qua"]["giu_nguyen"],
           sum(r["ket_qua"] == "giu_nguyen" for r in vb))
    ck.add("tong_hop.json", "loi_thuc_the_moi", tong["loi_thuc_the_moi"],
           sum(int(r["loi_thuc_the_moi"]) for r in seg_rows.values()))
    ck.add("tong_hop.json", "loi_khac_moi.nang", tong["loi_khac_moi"]["nang"],
           sum(int(r["loi_khac_moi_nang"]) for r in seg_rows.values()))
    ck.add("tong_hop.json", "loi_khac_moi.nhe", tong["loi_khac_moi"]["nhe"],
           sum(int(r["loi_khac_moi_nhe"]) for r in seg_rows.values()))
    ck.add("tong_hop.json", "loi_khac_moi.so_doan", tong["loi_khac_moi"]["so_doan"],
           sum(int(r["loi_khac_moi_nang"]) + int(r["loi_khac_moi_nhe"]) > 0 for r in seg_rows.values()))
    vbs = [r["van_ban_giu_dung"].split("/") for r in seg_rows.values()]
    ck.add("tong_hop.json", "van_ban_giu_dung (cộng theo đoạn) = 11/11",
           "%d/%d" % (tong["van_ban_luot"]["ket_qua"]["giu_nguyen"], tong["van_ban_luot"]["tong"]),
           "%d/%d" % (sum(int(a) for a, _ in vbs), sum(int(b) for _, b in vbs)))

    hy = []
    for h in sorted(hints, key=lambda x: x["stt"]):
        sid = h["segment_id"]
        p = pairs[sid]
        hy.append({
            "stt": h["stt"], "id": sid, "dom": h["domain"], "group": h["t22_group"],
            "suspect": h["t22_hy_mt2_nghi_sai"], "note": p.get("t22_note", ""),
            "text": p["text"], "raw_n": h["raw_pred_b_count"],
            "spans": h["span_decisions"], "accepted": h["accepted_hints"],
            "unsat": h["unsatisfied_hints"], "prompt_hints": h["prompt_hints"],
            "should": h["should_retranslate"], "skip": h["skip_reason"], "attempts": h["attempts"],
            "prompt": h.get("user_prompt"), "gen": h.get("generation"), "val": h.get("validation"),
            "decision": h["decision"],
            "base": p["baseline_en"], "cand": p["candidate_en"], "final": p["final_en"],
            "changed": p["changed"], "align": p.get("alignment_note", ""),
            "t25": seg_rows[sid], "ents": ent_rows[sid],
        })
        if p["decision"] != h["decision"]:
            ck.add("Hy-MT2", "decision của %s trùng giữa hint_log và pairs" % sid, h["decision"], p["decision"])
        for sd in h["span_decisions"]:
            if p["text"][sd["start"]:sd["end"]] != sd["raw_text"]:
                ck.add("Hy-MT2", "offset span B thô của %s" % sid, sd["raw_text"], p["text"][sd["start"]:sd["end"]])
    ck.add("Hy-MT2", "Bản cuối = bản ứng viên khi nhận, = bản gốc khi không nhận (số đoạn lệch)", 0,
           sum(1 for x in hy if x["final"] != (x["cand"] if x["decision"] == "accepted_retranslation" else x["base"])))
    # Câu "N đoạn còn lỗi không được dịch lại vì B không trả span CO_QUAN" trên thẻ T25.
    no_cq = sum(1 for x in hy if int(x["t25"]["sai_ro_truoc"]) > 0 and int(x["t25"]["van_sai"]) > 0
                and x["attempts"] == 0)
    ck.add("Hy-MT2", "Đoạn còn lỗi, không dịch lại đều không có span B thô nhãn CO_QUAN", no_cq,
           sum(1 for x in hy if int(x["t25"]["sai_ro_truoc"]) > 0 and int(x["t25"]["van_sai"]) > 0
               and x["attempts"] == 0 and len(x["spans"]) == x["raw_n"]
               and not any(sd["label"] == "CO_QUAN" for sd in x["spans"])))
    examples = []
    for sid, label, expect in EXAMPLES:
        row = seg_rows.get(sid)
        ck.add("Ví dụ", "Đánh giá T25 của ví dụ %s" % sid, expect, row and row["danh_gia_quyet_dinh"])
        examples.append({"id": sid, "k": label, "d": row["nhan_xet"] if row else ""})

    cmd = B.text("02_ab_public_test_120/command.txt")
    appendix = B.text("Muc-7-Phu-luc-tai-lap.md")
    m_ab = re.search(r"main@([0-9a-f]+)", cmd)
    m_main = re.search(r"LegalNER-Zero@([0-9a-f]{7,40})", appendix)
    ab_code = "main@" + m_ab.group(1) if m_ab else ""
    main_code = "main@" + m_main.group(1)[:7] if m_main else ab_code
    meta = {
        "zip": os.path.basename(bundle.path), "zip_sha256": bundle.sha256,
        "code": main_code,
        "ab_code": ab_code,
        "scores_sha256": hashlib.sha256(B.raw("02_ab_public_test_120/eval/scores.json")).hexdigest(),
        "tong_hop_sha256": hashlib.sha256(B.raw("04_demo_eval_t25/tong_hop.json")).hexdigest(),
        "scorer": scores_json.get("scorer", ""),
        "checkpoint": run_ab.get("checkpoint"), "revision": run_ab.get("revision"),
        "threshold": run_ab.get("threshold"), "device": run_ab.get("device"),
        "batch_size": run_ab.get("batch_size"),
        "run_b": run_ab["modes"]["B"], "run_a": run_ab["modes"]["A"],
        "t24_model": {k: run24["model"].get(k) for k in ["gpu_name", "dtype", "parameter_count", "do_sample", "num_beams"]},
        "t24_seconds": run24.get("total_inference_seconds"),
        "t24_filter": run24.get("filter_stats"),
        "nfiles": len(sums),
        "nchecks": len(ck.items),
    }
    data = {"meta": meta, "scores": scores_json, "tong": tong, "ner": ner, "hy": hy, "examples": examples}
    return data, ck


def render_html(data):
    """Nhúng dữ liệu vào TEMPLATE; chặn `</script>` và U+2028/2029 phá khối JSON."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return TEMPLATE.replace("/*__DATA__*/null", payload)


def main(argv=None):
    # Console Windows mặc định cp1252, không in được tiếng Việt.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", help="đường dẫn tới legalner_zero_bundle_20261202.zip")
    ap.add_argument("-o", "--out", default=os.path.join(repo, "outputs", "demo_viewer", "demo_viewer.html"))
    args = ap.parse_args(argv)

    data, ck = build(Bundle(args.zip))
    print("Kiểm tra số liệu: %d/%d khớp" % (len(ck.items) - len(ck.failed), len(ck.items)))
    if ck.failed:
        for c in ck.failed:
            print("  LỆCH [%s] %s: kỳ vọng %r, thực tế %r" % (c["group"], c["name"], c["expected"], c["actual"]))
        print("Không ghi HTML vì số liệu không khớp.")
        return 1
    html = render_html(data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print("Đã ghi %s (%d KB)" % (args.out, len(html.encode("utf-8")) // 1024))
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<meta name="referrer" content="no-referrer">
<title>LegalNER-Zero: demo viewer gói T29</title>
<style>
:root{
  --bg:#f4f6f8; --surface:#ffffff; --sunk:#f8f9fb; --ink:#17202b; --ink2:#3c4756; --muted:#657080; --faint:#98a1ad;
  --rule:#dfe3e8; --rule2:#c9cfd7; --accent:#1d4e89; --accent-ink:#ffffff; --accent-soft:#e8eef7;
  --cq:#0e7490; --cq-bg:rgba(14,116,144,.11); --vb:#b45309; --vb-bg:rgba(180,83,9,.11);
  --sysA:#9aa3af; --sysB:#1d4e89;
  --good:#1e7b4f; --good-bg:#e7f3ec; --bad:#b42318; --bad-bg:#fbeceb; --warn:#9a6700; --warn-bg:#fbf3df;
  --ins:#dcefe2; --ins-ink:#14532d; --del:#f8e1df; --del-ink:#8a1f17;
  --display:"Bahnschrift","Segoe UI Variable Display","Segoe UI",system-ui,sans-serif;
  --sans:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
  --doc:"Cambria","Georgia","Times New Roman",serif;
  --mono:"Cascadia Mono","Consolas",ui-monospace,monospace;
}
:root[data-theme=dark]{
  --bg:#0f1318; --surface:#171c23; --sunk:#1c222a; --ink:#e6e9ed; --ink2:#c3c9d1; --muted:#8e98a5; --faint:#66707c;
  --rule:#29303a; --rule2:#38414c; --accent:#8fb3e6; --accent-ink:#0f1318; --accent-soft:#1c2a3d;
  --cq:#4fb8cc; --cq-bg:rgba(79,184,204,.15); --vb:#e39a55; --vb-bg:rgba(227,154,85,.15);
  --sysA:#69727e; --sysB:#8fb3e6;
  --good:#5fbf8a; --good-bg:#16291f; --bad:#ef8076; --bad-bg:#2e1a19; --warn:#d9b25a; --warn-bg:#2b2414;
  --ins:#1b3626; --ins-ink:#9ee0b5; --del:#3d2020; --del-ink:#f3aaa2;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:14px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
button{font:inherit;color:inherit;cursor:pointer}
input{font:inherit;color:inherit}
code,.mono{font-family:var(--mono);font-size:.9em}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.wrap{max-width:1440px;margin:0 auto;padding:0 28px}
.muted{color:var(--muted)}.faint{color:var(--faint)}
@media (prefers-reduced-motion:reduce){*{transition:none!important;scroll-behavior:auto!important}}

/* ---------- app bar ---------- */
.bar{background:var(--surface);border-bottom:1px solid var(--rule)}
.bar-in{display:flex;align-items:stretch;gap:32px;min-height:60px}
.ident{display:flex;flex-direction:column;justify-content:center;padding:10px 0}
.ident .name{font:600 18px/1.1 var(--display);letter-spacing:.005em}
.ident .what{font-size:12.5px;color:var(--muted);margin-top:2px}
.tabs{display:flex;gap:4px;align-self:stretch}
.tab{border:0;background:transparent;padding:0 14px;display:flex;flex-direction:column;justify-content:center;align-items:flex-start;color:var(--muted);border-bottom:2px solid transparent;margin-bottom:-1px}
.tab .t{font:600 14px/1.2 var(--display)}
.tab .s{font-size:12px;margin-top:2px}
.tab[aria-selected=true]{color:var(--ink);border-bottom-color:var(--accent)}
.tab:not([aria-selected=true]):hover{color:var(--ink)}
.tools{margin-left:auto;display:flex;align-items:center;gap:8px}
.iconbtn{border:1px solid var(--rule2);background:var(--surface);border-radius:4px;padding:5px 10px;font-size:12.5px}
.iconbtn:hover{border-color:var(--accent)}
.jumpbtn{border:1px solid var(--rule2);background:var(--surface);border-radius:4px;padding:2px 9px;font-size:12px;color:var(--accent);font-weight:500}
.jumpbtn:hover{border-color:var(--accent);background:var(--accent-soft)}
.prov{display:flex;flex-wrap:wrap;gap:4px 26px;padding:9px 28px;font-size:12px;color:var(--muted)}
.prov span b{color:var(--ink2);font-weight:600}
.prov code{color:var(--ink2)}

/* ---------- page structure ---------- */
main{padding:18px 0 60px}
.panel{display:none}.panel.on{display:block}
.sec-h{display:flex;align-items:baseline;gap:14px;margin:26px 0 10px;flex-wrap:wrap}
.sec-h:first-child{margin-top:4px}
.sec-h h2{font:600 18px/1.25 var(--display);margin:0}
.sec-h h3{font:600 15px/1.3 var(--display);margin:0}
.sec-h .sub{color:var(--muted);font-size:13px}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:6px}
.chip{display:inline-flex;align-items:center;gap:6px;border-radius:4px;padding:0 7px;font-size:12px;font-weight:500;border:1px solid var(--rule);background:var(--surface);color:var(--ink2);white-space:nowrap;line-height:20px}
.chip.good::before,.chip.bad::before,.chip.warn::before,.chip.acc::before{content:"";width:6px;height:6px;border-radius:50%;flex:none}
.chip.good::before{background:var(--good)}.chip.bad::before{background:var(--bad)}.chip.warn::before{background:var(--warn)}.chip.acc::before{background:var(--accent)}
.chip.cq{color:var(--cq);border-color:color-mix(in srgb,var(--cq) 35%,transparent);background:var(--cq-bg)}
.chip.vb{color:var(--vb);border-color:color-mix(in srgb,var(--vb) 35%,transparent);background:var(--vb-bg)}
.dot{width:8px;height:8px;border-radius:2px;display:inline-block;flex:none}
.dot.cq{background:var(--cq)}.dot.vb{background:var(--vb)}
.note{display:flex;gap:10px;align-items:flex-start;padding:10px 14px;font-size:13px;color:var(--ink2);border-left:3px solid var(--warn);background:var(--warn-bg);border-radius:0 4px 4px 0}
.note b{color:var(--ink)}

/* ---------- toolbar ---------- */
.toolbar{position:sticky;top:0;z-index:20;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(6px);padding:10px 0;margin:0 0 6px;border-bottom:1px solid var(--rule)}
.toolbar .row{display:flex;gap:8px 12px;align-items:center;flex-wrap:wrap}
.seg{display:inline-flex;background:var(--surface);border:1px solid var(--rule2);border-radius:5px;overflow:hidden}
.seg button{border:0;border-right:1px solid var(--rule);background:transparent;padding:6px 12px;font-size:13px;color:var(--ink2);white-space:nowrap}
.seg button:last-child{border-right:0}
.seg button[aria-pressed=true]{background:var(--accent);color:var(--accent-ink);font-weight:600}
.seg button .c{opacity:.75;font-variant-numeric:tabular-nums;margin-left:6px}
.tog{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--rule2);background:var(--surface);border-radius:5px;padding:5px 10px;font-size:13px;user-select:none;cursor:pointer}
.tog input{accent-color:var(--accent);margin:0}
.tog:has(input:checked){border-color:var(--accent);color:var(--accent)}
.search{flex:1;min-width:200px;max-width:320px;border:1px solid var(--rule2);background:var(--surface);border-radius:5px;padding:6px 10px}
.search:focus{outline:2px solid var(--accent-soft);border-color:var(--accent)}
.count{margin-left:auto;color:var(--muted);font-size:13px;font-variant-numeric:tabular-nums}

/* ---------- results table ---------- */
.scope{display:flex;gap:10px 14px;align-items:baseline;flex-wrap:wrap;margin:16px 0 10px}
.scope h2{font:600 18px/1.25 var(--display);margin:0}
.scope .m{font-size:12.5px;color:var(--muted)}
.results{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:14px;align-items:start}
.rt-wrap{overflow-x:auto}
table.rt{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
.rt th{font-weight:600;color:var(--muted);font-size:12px;padding:8px 10px;text-align:right;white-space:nowrap}
.rt thead tr:first-child th{color:var(--ink2);font-size:12.5px;text-align:center;border-bottom:1px solid var(--rule)}
.rt thead tr:last-child th{border-bottom:1px solid var(--rule2)}
.rt th.l,.rt td.l,.rt thead tr:first-child th.l{text-align:left}
.rt thead tr:first-child th[rowspan]{border-bottom:1px solid var(--rule2);vertical-align:bottom;text-align:right}
.rt thead tr:first-child th.l[rowspan]{text-align:left}
.rt td{padding:10px;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap}
.rt .grp{border-left:1px solid var(--rule)}
.rt .f1{background:color-mix(in srgb,var(--accent-soft) 55%,transparent)}
.rt tr.micro td{font-weight:600;border-top:1px solid var(--rule2);border-bottom:0}
.rt td.lab{display:flex;align-items:center;gap:8px;font-weight:600}
.rt .b{color:var(--ink);font-weight:600}
.rt .a{color:var(--muted)}
.rt .d{font-size:12.5px;font-weight:600}
.d.up{color:var(--good)}.d.down{color:var(--bad)}.d.eq{color:var(--muted)}
.rt .cnt{color:var(--ink2);font-size:12.5px}
.rt-foot{display:flex;gap:10px 18px;flex-wrap:wrap;align-items:center;padding:10px 14px;border-top:1px solid var(--rule);font-size:12px;color:var(--muted)}
.rt-foot .k{display:inline-flex;align-items:center;gap:6px}
.rt-foot .k i{width:12px;height:3px;border-radius:2px;display:inline-block}
.f1bar{display:block;height:3px;margin-top:4px;background:var(--rule);border-radius:2px;position:relative}
.f1bar span{position:absolute;inset:0 auto 0 0;border-radius:2px}
.aside{padding:14px 16px}
.aside h3{font:600 14px/1.3 var(--display);margin:0 0 10px}
.kv{display:grid;grid-template-columns:1fr auto;gap:7px 12px;font-size:13px;margin:0}
.kv dt{color:var(--muted)}.kv dd{margin:0;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}
.aside hr{border:0;border-top:1px solid var(--rule);margin:12px 0}
.aside .foot{font-size:12px;color:var(--muted);margin-top:10px;line-height:1.5}

/* ---------- explorer ---------- */
.explorer{display:grid;grid-template-columns:320px minmax(0,1fr);gap:14px;align-items:start}
.list{max-height:calc(100vh - 130px);overflow:auto;position:sticky;top:64px}
.item{display:block;width:100%;text-align:left;border:0;border-bottom:1px solid var(--rule);background:transparent;padding:9px 14px 9px 12px;border-left:3px solid transparent}
.item:last-child{border-bottom:0}
.item:hover{background:var(--sunk)}
.item[aria-current=true]{background:var(--accent-soft);border-left-color:var(--accent)}
.item .top{display:flex;align-items:center;gap:8px}
.item .id{font:500 12.5px var(--mono)}
.item .dm{font-size:11px;color:var(--muted);min-width:34px}
.item .flag{margin-left:auto;font-size:11.5px;color:var(--accent);font-weight:600}
.item .meta{display:flex;gap:10px;margin-top:3px;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;padding-left:42px;white-space:nowrap}
.item .meta .cx{margin-left:auto;color:var(--accent)}
.item .meta b{color:var(--ink2);font-weight:600}
.tick{color:var(--good);font-weight:600}.cross{color:var(--bad);font-weight:600}
.empty{padding:30px;text-align:center;color:var(--muted)}
.detail{display:flex;flex-direction:column;gap:14px;min-width:0}
.dh{padding:14px 20px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;border-bottom:1px solid var(--rule)}
.dh h3{font:600 15.5px var(--mono);margin:0 8px 0 0}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12px;color:var(--muted);padding:9px 20px;border-bottom:1px solid var(--rule);align-items:center;background:var(--sunk)}
.legend .sw{display:inline-flex;align-items:center;gap:6px}
.lanes{padding:4px 20px 12px}
.lane{display:grid;grid-template-columns:120px minmax(0,1fr);gap:18px;padding:12px 0;border-bottom:1px solid var(--rule)}
.lane:last-child{border-bottom:0}
.lane .who{font-size:12px;padding-top:5px}
.lane .who b{display:flex;align-items:center;gap:7px;font-size:13px;color:var(--ink);font-weight:600}
.lane .who b i{width:3px;height:14px;border-radius:2px}
.lane .who span{color:var(--muted);display:block;margin-top:2px;line-height:1.35}
.legal{font:16.5px/1.95 var(--doc);color:var(--ink);word-wrap:break-word;white-space:pre-wrap;max-width:78ch}
.legal.small{font-size:15px;line-height:1.85}
mark.sp{background:transparent;color:inherit;border-radius:2px;padding:2px 1px;box-decoration-break:clone;-webkit-box-decoration-break:clone;cursor:help}
mark.sp.CO_QUAN{background:var(--cq-bg);box-shadow:inset 0 -2px 0 var(--cq)}
mark.sp.VAN_BAN{background:var(--vb-bg);box-shadow:inset 0 -2px 0 var(--vb)}
mark.sp.fp.CO_QUAN{background:repeating-linear-gradient(135deg,var(--cq-bg) 0 4px,transparent 4px 8px);box-shadow:inset 0 0 0 1px var(--cq)}
mark.sp.fp.VAN_BAN{background:repeating-linear-gradient(135deg,var(--vb-bg) 0 4px,transparent 4px 8px);box-shadow:inset 0 0 0 1px var(--vb)}
mark.sp.rej{background:repeating-linear-gradient(135deg,rgba(128,128,128,.16) 0 4px,transparent 4px 8px);box-shadow:inset 0 0 0 1px var(--faint);text-decoration:line-through;text-decoration-color:var(--bad)}
mark.sp.hl{outline:2px solid var(--accent);outline-offset:1px}
sup.bd{font:600 10px var(--sans);margin:0 2px 0 1px;padding:0 3px;border-radius:2px;vertical-align:super}
sup.bd.ok{color:var(--good);background:var(--good-bg)}
sup.bd.no{color:var(--bad);background:var(--bad-bg)}
sup.bd.miss{color:var(--faint);border:1px solid var(--rule)}
.noent{font:italic 12px var(--sans);color:var(--faint);margin-top:2px}
table.t{width:100%;border-collapse:collapse;font-size:13px}
table.t th{font-size:12px;color:var(--muted);text-align:left;font-weight:600;padding:7px 10px;border-bottom:1px solid var(--rule2)}
table.t td{padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
table.t tr:last-child td{border-bottom:0}
table.t td.num{font-variant-numeric:tabular-nums;font-family:var(--mono);font-size:12px;white-space:nowrap}
table.t tr.hov td{background:var(--accent-soft)}
.subh{font:600 14px var(--display);padding:14px 20px 8px;display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.subh .muted{font:400 12.5px var(--sans)}
.tblwrap{padding:0 20px 14px;overflow-x:auto}
.ctxblk{margin:0 20px 16px;border:1px solid var(--rule);border-radius:4px;overflow:hidden}
.cb{display:grid;grid-template-columns:130px minmax(0,1fr);border-bottom:1px solid var(--rule)}
.cb:last-child{border-bottom:0}
.cb .lab{padding:10px 12px;font-size:12.5px;font-weight:600;color:var(--ink2);background:var(--sunk);border-right:1px solid var(--rule)}
.cb .lab small{display:block;font-weight:400;color:var(--muted);margin-top:2px;font-family:var(--mono);font-size:11px}
.cb .tx{padding:10px 14px}
.cb.target .lab{color:var(--accent);box-shadow:inset 3px 0 0 var(--accent)}
.cb.heading .tx{font-weight:600}

/* ---------- tab 2 ---------- */
.summ{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr)}
.summ>div{padding:16px 20px}
.summ>div+div{border-left:1px solid var(--rule)}
.summ h3{font:600 15px/1.3 var(--display);margin:0 0 4px}
.summ .lead{font-size:13px;color:var(--muted);margin:0 0 14px}
.strip{display:grid;grid-template-columns:repeat(20,minmax(0,1fr));gap:3px}
.cell{border:0;padding:0;height:46px;border-radius:3px;display:flex;flex-direction:column;justify-content:space-between;align-items:center;font:600 12px var(--display);position:relative;background:var(--sunk);color:var(--muted);box-shadow:inset 0 0 0 1px var(--rule)}
.cell .no{padding-top:6px}
.cell .ev{width:100%;height:5px;border-radius:0 0 3px 3px}
.cell.d-acc{background:var(--accent);color:var(--accent-ink);box-shadow:none}
.cell.d-rej{background:var(--surface);color:var(--bad);box-shadow:inset 0 0 0 2px var(--bad)}
.cell.d-ok{background:var(--sunk)}
.cell.d-nohint{background:repeating-linear-gradient(135deg,var(--sunk) 0 4px,var(--rule) 4px 6px)}
.cell .ev.e-good{background:var(--good)}.cell .ev.e-bad{background:var(--bad)}.cell .ev.e-warn{background:var(--warn)}
.cell[aria-current=true]{outline:2px solid var(--ink);outline-offset:2px}
.cell:hover{filter:brightness(.95)}
.stripaxis{display:grid;grid-template-columns:repeat(20,minmax(0,1fr));gap:3px;margin-top:4px;font-size:11px;color:var(--muted)}
.stripaxis span{text-align:center}
.keys{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 20px;margin-top:14px;font-size:12.5px}
.keys .k{display:flex;align-items:center;gap:8px}
.keys .sq{width:14px;height:14px;border-radius:2px;flex:none;box-shadow:inset 0 0 0 1px var(--rule)}
.keys .bar5{width:14px;height:5px;border-radius:1px;flex:none}
.keys .n{margin-left:auto;font-variant-numeric:tabular-nums;font-weight:600}
.keys h4{grid-column:1/-1;margin:6px 0 0;font-size:12px;color:var(--muted);font-weight:600}
.findings{width:100%;border-collapse:collapse;font-size:13px}
.findings td{padding:9px 0;border-bottom:1px solid var(--rule);vertical-align:baseline}
.findings tr:last-child td{border-bottom:0}
.findings td.v{font:600 22px/1 var(--display);font-variant-numeric:tabular-nums;width:84px;color:var(--ink)}
.findings td.v small{font-size:14px;color:var(--muted);font-weight:500}
.findings .s{display:block;font-size:12px;color:var(--muted);margin-top:2px}
.summ .note{margin-top:12px}
.row3{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:14px;margin-top:14px}
.cqchart,.examples{padding:16px 20px}
.cqchart h3,.examples h3{font:600 15px/1.3 var(--display);margin:0 0 10px}
.stack{display:flex;height:22px;border-radius:3px;overflow:hidden}
.stack span{display:flex;align-items:center;justify-content:center;font:600 12px var(--display);color:#fff;white-space:nowrap;overflow:hidden;border-right:1px solid var(--surface)}
.stack span:last-child{border-right:0}
.stack .s-ok{background:var(--good)}.stack .s-var{background:var(--warn)}.stack .s-bad{background:var(--bad)}
:root[data-theme=dark] .stack span{color:#0f1318}
.stackrow{display:grid;grid-template-columns:70px 1fr;gap:12px;align-items:center;margin:7px 0}
.stackrow .k{font-size:12.5px;color:var(--muted)}
.kq{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.alt{font-size:12.5px;color:var(--ink2);margin:12px 0 0;padding-top:10px;border-top:1px solid var(--rule)}
.exlist{display:flex;flex-direction:column}
.ex{border:0;border-bottom:1px solid var(--rule);background:transparent;padding:9px 8px 9px 10px;text-align:left;display:grid;grid-template-columns:130px minmax(0,1fr);gap:2px 12px;border-left:3px solid transparent}
.ex:last-child{border-bottom:0}
.ex:hover{background:var(--sunk)}
.ex[aria-current=true]{border-left-color:var(--accent);background:var(--accent-soft)}
.ex .k{font-weight:600;font-size:13px}
.ex .id{font:500 12px var(--mono);color:var(--muted);grid-row:2}
.ex .d{font-size:12.5px;color:var(--ink2);grid-row:1/3;grid-column:2;align-self:center}
.hylist .item .meta{flex-direction:column;gap:1px;padding-left:28px}
.hylist .item .dm{min-width:0}
.st{display:inline-flex;align-items:center;gap:6px}
.st::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--faint)}
.st.good::before{background:var(--good)}.st.bad::before{background:var(--bad)}.st.warn::before{background:var(--warn)}.st.acc::before{background:var(--accent)}
.steps{display:flex;flex-direction:column}
.step{display:grid;grid-template-columns:44px minmax(0,1fr);padding:0 20px 0 12px}
.step .rail{display:flex;flex-direction:column;align-items:center}
.step .sn{width:24px;height:24px;border-radius:50%;background:var(--accent);color:var(--accent-ink);font:600 12.5px var(--display);display:flex;align-items:center;justify-content:center;margin-top:16px;flex:none}
.step .sn.off{background:var(--surface);color:var(--muted);box-shadow:inset 0 0 0 1px var(--rule2)}
.step .ln{flex:1;width:1px;background:var(--rule2);margin-top:4px}
.step:last-child .ln{display:none}
.step .body{padding:15px 0 18px;border-bottom:1px solid var(--rule);min-width:0}
.step:last-child .body{border-bottom:0}
.step h4{margin:2px 0 10px;font:600 14.5px var(--display);display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.step h4 .src{font:400 12px var(--sans);color:var(--faint);margin-left:auto}
.prompt{font:12.5px/1.6 var(--mono);white-space:pre-wrap;background:var(--sunk);border:1px solid var(--rule);border-radius:4px;padding:12px 14px;margin:0;color:var(--ink2);word-break:break-word}
.prompt .hint{background:var(--accent-soft);color:var(--accent);padding:0 2px;font-weight:600}
.cmp{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.cmp .col{border:1px solid var(--rule);border-radius:4px;overflow:hidden;min-width:0}
.cmp .col .h{padding:7px 12px;font-size:12.5px;font-weight:600;color:var(--ink2);background:var(--sunk);border-bottom:1px solid var(--rule);display:flex;gap:8px;align-items:center}
.cmp .col .h .faint{font-weight:400;font-family:var(--mono);font-size:11.5px}
.cmp .col .x{padding:10px 12px;font:15px/1.7 var(--doc);white-space:pre-wrap;word-break:break-word}
.cmp.three{grid-template-columns:1fr}
ins.df{background:var(--ins);color:var(--ins-ink);text-decoration:none;padding:0 1px}
del.df{background:var(--del);color:var(--del-ink);text-decoration:line-through;padding:0 1px}
.termhl{box-shadow:inset 0 -2px 0 var(--accent);font-weight:700}
.gates{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));border:1px solid var(--rule);border-radius:4px;overflow:hidden}
.gate{display:flex;gap:8px;align-items:center;font-size:12.5px;padding:6px 10px;border-bottom:1px solid var(--rule);border-right:1px solid var(--rule);margin:0 -1px -1px 0}
.gate.f{background:var(--bad-bg);color:var(--bad);font-weight:600}
.gate .ic{font-weight:700;width:14px;text-align:center}
.gate.p .ic{color:var(--good)}
.verdict{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:2px 0 10px}
.verdict b{font:600 13.5px var(--display)}
.mini{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));border:1px solid var(--rule);border-radius:4px;overflow:hidden;margin-bottom:10px}
.mini div{padding:7px 10px;font-size:12px;color:var(--muted);border-right:1px solid var(--rule);border-bottom:1px solid var(--rule);margin:0 -1px -1px 0}
.mini b{display:block;color:var(--ink);font:600 16px var(--display);font-variant-numeric:tabular-nums;margin-top:1px}
ul.errs{margin:6px 0 0;padding-left:18px;font-size:13px}
ul.errs li{margin:4px 0}
.quote{font-size:13px;color:var(--ink2);border-left:2px solid var(--rule2);padding:2px 0 2px 12px;margin:10px 0 0}

#tip{position:fixed;z-index:100;pointer-events:none;background:#17202b;color:#f1f3f5;font-size:12px;line-height:1.45;padding:8px 10px;border-radius:4px;max-width:340px;box-shadow:0 6px 20px rgba(0,0,0,.2);opacity:0}
#tip.on{opacity:1}

@media (max-width:1180px){
  .results,.summ,.row3{grid-template-columns:1fr}
  .summ>div+div{border-left:0;border-top:1px solid var(--rule)}
}
@media (max-width:860px){
  .bar-in{flex-wrap:wrap;gap:8px}
  .explorer{grid-template-columns:1fr}
  .list{position:static;max-height:320px}
  .lane{grid-template-columns:1fr;gap:4px}
  .cmp{grid-template-columns:1fr}
  .wrap,.prov{padding-left:14px;padding-right:14px}
  .strip,.stripaxis{grid-template-columns:repeat(10,minmax(0,1fr))}
}
</style>
</head>
<body>
<header class="bar">
  <div class="wrap bar-in">
    <div class="ident"><span class="name">LegalNER-Zero</span><span class="what">Demo viewer cho gói T29, dữ liệu đã khóa ngày 02/12/2026</span></div>
    <nav class="tabs" role="tablist" aria-label="Phần của demo">
      <button class="tab" role="tab" id="tab-ner" aria-controls="p-ner" aria-selected="true" type="button"><span class="t">NER zero-shot: A và B</span><span class="s">120 đoạn public test</span></button>
      <button class="tab" role="tab" id="tab-hy" aria-controls="p-hy" aria-selected="false" type="button"><span class="t">Dịch lại Hy-MT2 với HY_TERMS</span><span class="s">20 đoạn T24–T25</span></button>
    </nav>
    <div class="tools">
      <button class="iconbtn" id="theme" type="button" aria-label="Đổi giao diện sáng hoặc tối">Giao diện tối</button>
    </div>
  </div>
</header>
<div class="wrap prov" id="stamp"></div>

<main class="wrap">
  <!-- ===================== TAB 1 ===================== -->
  <section class="panel on" id="p-ner" role="tabpanel" aria-labelledby="tab-ner">
    <div class="toolbar">
      <div class="row">
        <div class="seg" id="domseg" role="group" aria-label="Lọc theo miền"></div>
        <label class="tog"><input type="checkbox" id="f-diff"> Chỉ đoạn A ≠ B</label>
        <label class="tog"><input type="checkbox" id="f-gold"> Có thực thể chuẩn</label>
        <label class="tog"><input type="checkbox" id="f-ctx"> B có đọc thêm ngữ cảnh</label>
        <input class="search" id="f-q" type="search" placeholder="Tìm ID hoặc chữ trong đoạn…">
        <span class="count" id="ner-count"></span>
      </div>
    </div>

    <div class="scope" id="scope"></div>
    <div id="scores"></div>

    <div class="sec-h"><h2>Từng đoạn</h2><span class="sub">Chọn một đoạn để so span của nhãn chuẩn, A và B. Phím ↑ và ↓ chuyển đoạn.</span></div>
    <div class="explorer">
      <div class="card list" id="ner-list" role="listbox" aria-label="Danh sách đoạn"></div>
      <div class="detail" id="ner-detail"></div>
    </div>
  </section>

  <!-- ===================== TAB 2 ===================== -->
  <section class="panel" id="p-hy" role="tabpanel" aria-labelledby="tab-hy">
    <div class="sec-h"><h2>Dịch lại có gợi ý thuật ngữ</h2><span class="sub">T24 chạy pipeline, T25 chấm độc lập. Kết quả minh họa ứng dụng, không dùng để ước lượng hiệu quả trên toàn miền.</span></div>
    <div class="card summ" id="hysum"></div>
    <div class="row3">
      <div class="card cqchart" id="cqchart"></div>
      <div class="card examples" id="examples"></div>
    </div>
    <div class="sec-h"><h2>Năm bước của một đoạn</h2><span class="sub">Câu gốc, span B và bộ lọc, prompt HY_TERMS, so sánh bản dịch, cổng hậu kiểm và chấm T25</span></div>
    <div class="explorer">
      <div class="card list hylist" id="hy-list" role="listbox" aria-label="20 đoạn demo"></div>
      <div class="detail" id="hy-detail"></div>
    </div>
  </section>

</main>
<div id="tip" role="tooltip"></div>

<script id="data" type="application/json">/*__DATA__*/null</script>
<script>
"use strict";
(function(){
const D = JSON.parse(document.getElementById("data").textContent);
const $ = (s, r) => (r || document).querySelector(s);
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
const f3 = v => v.toFixed(3).replace(".", ",");
const f2 = v => v.toFixed(2).replace(".", ",");
const sgn = (v, d) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(d).replace(".", ",");
const DOM_VI = {Bat_dong_san:"Bất động sản", Thu_tuc_to_tung:"Thủ tục tố tụng", all:"Cả hai miền"};
const DOM_SH = {Bat_dong_san:"BĐS", Thu_tuc_to_tung:"TTTT"};
const LAB = ["CO_QUAN","VAN_BAN"];
const shortId = id => id.split("/")[1] || id;

/* ---------------- storage (an toàn) ---------------- */
const store = {
  get(k){ try { return window.localStorage.getItem(k); } catch(e){ return null; } },
  set(k,v){ try { window.localStorage.setItem(k,v); } catch(e){} }
};

/* ---------------- tooltip ---------------- */
const tip = $("#tip");
document.addEventListener("mouseover", e => {
  const t = e.target.closest("[data-tip]");
  if (!t) { tip.classList.remove("on"); return; }
  tip.innerHTML = t.getAttribute("data-tip");
  tip.classList.add("on");
  const g = t.getAttribute("data-grp");
  document.querySelectorAll(".hl").forEach(x => x.classList.remove("hl"));
  if (g) document.querySelectorAll('[data-grp="'+g+'"]').forEach(x => x.classList.add("hl"));
});
document.addEventListener("mousemove", e => {
  if (!tip.classList.contains("on")) return;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 16;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
});
document.addEventListener("mouseout", e => {
  if (e.target.closest && e.target.closest("[data-tip]") && !(e.relatedTarget && e.relatedTarget.closest && e.relatedTarget.closest("[data-tip]"))) {
    tip.classList.remove("on");
    document.querySelectorAll(".hl").forEach(x => x.classList.remove("hl"));
  }
});

/* ---------------- theme ---------------- */
const root = document.documentElement;
const saved = store.get("lnz-theme");
const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
root.setAttribute("data-theme", saved || (prefersDark ? "dark" : "light"));
$("#theme").addEventListener("click", () => {
  const t = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", t); store.set("lnz-theme", t);
});

/* ---------------- header ---------------- */
const M = D.meta;
$("#stamp").innerHTML =
  '<span>Gói <b>' + esc(M.zip) + '</b></span>' +
  '<span title="' + esc(M.zip_sha256) + '">SHA-256 <code>' + esc(M.zip_sha256.slice(0,16)) + '…</code></span>' +
  '<span' + (M.ab_code && M.ab_code !== M.code ? ' title="Lượt suy luận NER A/B T18: ' + esc(M.ab_code) + '"' : '') + '>Mã nguồn <code>' + esc(M.code) + '</code></span>' +
  '<span>' + esc(M.nfiles) + '/' + esc(M.nfiles) + ' tệp khớp SHA256SUMS</span>' +
  '<span>' + esc(M.nchecks) + '/' + esc(M.nchecks) + ' phép đối chiếu số liệu khớp khi sinh trang</span>' +
  '<span>Chạy offline: không cần Internet, GPU hay server</span>';
const syncThemeBtn = () => { $("#theme").textContent = root.getAttribute("data-theme") === "dark" ? "Giao diện sáng" : "Giao diện tối"; };
syncThemeBtn();
$("#theme").addEventListener("click", syncThemeBtn);

/* ---------------- tabs ---------------- */
const tabs = {ner: $("#tab-ner"), hy: $("#tab-hy")};
function showTab(k){
  for (const [key, b] of Object.entries(tabs)) {
    b.setAttribute("aria-selected", key === k ? "true" : "false");
    $("#p-" + key).classList.toggle("on", key === k);
  }
  if (location.hash !== "#" + k) history.replaceState(null, "", "#" + k);
}
tabs.ner.addEventListener("click", () => showTab("ner"));
tabs.hy.addEventListener("click", () => showTab("hy"));
window.addEventListener("hashchange", () => showTab(location.hash === "#hy" ? "hy" : "ner"));

/* ================== span rendering ================== */
// spans: [{s,e,cls,tip,grp,badge}] — vẽ trên text; xử lý được span chồng nhau
function renderSpans(text, spans){
  if (!spans.length) return esc(text);
  const bset = new Set([0, text.length]);
  spans.forEach(sp => { bset.add(sp.s); bset.add(sp.e); });
  const b = [...bset].sort((x,y) => x-y);
  let out = "";
  for (let i = 0; i < b.length - 1; i++) {
    const s = b[i], e = b[i+1];
    const piece = esc(text.slice(s, e));
    const cov = spans.filter(sp => sp.s <= s && sp.e >= e).sort((x,y) => (x.e-x.s) - (y.e-y.s));
    if (!cov.length) { out += piece; continue; }
    const sp = cov[0];
    out += '<mark class="sp ' + sp.cls + '" data-grp="' + esc(sp.grp) + '" data-tip="' + esc(sp.tip) + '">' + piece + '</mark>';
    spans.filter(x => x.e === e && x.badge).forEach(x => { out += x.badge; });
  }
  return out;
}

/* ================== TAB 1: NER ================== */
const S = D.scores;
const key = e => e.s + ":" + e.e + ":" + e.l;
D.ner.forEach(seg => {
  const g = new Set(seg.g.map(key)), a = new Set(seg.a.map(key)), b = new Set(seg.b.map(key));
  seg.gs = g; seg.as = a; seg.bs = b;
  seg.aTP = seg.a.filter(e => g.has(key(e))).length; seg.aFP = seg.a.length - seg.aTP;
  seg.bTP = seg.b.filter(e => g.has(key(e))).length; seg.bFP = seg.b.length - seg.bTP;
  seg.aFN = seg.g.length - seg.aTP; seg.bFN = seg.g.length - seg.bTP;
  seg.diff = a.size !== b.size || [...a].some(k => !b.has(k));
  seg.hasCtx = !!(seg.ctx.heading || seg.ctx.before || seg.ctx.after);
  seg.search = (seg.id + " " + seg.text).toLowerCase();
});

const st = {dom: "all", diff: false, gold: false, ctx: false, q: "", sel: null};

// domain segmented control
const domCounts = {all: D.ner.length};
D.ner.forEach(s => domCounts[s.dom] = (domCounts[s.dom] || 0) + 1);
$("#domseg").innerHTML = ["all","Bat_dong_san","Thu_tuc_to_tung"].map(d =>
  '<button type="button" data-d="' + d + '" aria-pressed="' + (d === "all") + '">' + DOM_VI[d] + '<span class="c">' + domCounts[d] + '</span></button>').join("");
$("#domseg").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  st.dom = b.dataset.d;
  $("#domseg").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b));
  renderScores(); renderList();
});
[["f-diff","diff"],["f-gold","gold"],["f-ctx","ctx"]].forEach(([id,k]) =>
  $("#"+id).addEventListener("change", e => { st[k] = e.target.checked; renderList(); }));
$("#f-q").addEventListener("input", e => { st.q = e.target.value.trim().toLowerCase(); renderList(); });

function deltaCls(v){ return Math.abs(v) < 5e-4 ? "eq" : v > 0 ? "up" : "down"; }
function renderScores(){
  const d = st.dom, A = S.scores["A|" + d], Bv = S.scores["B|" + d];
  let ctx;
  if (d === "all") { const r = M.run_b; ctx = {n: D.ner.length, differs: r.with_context_count, heading: r.heading_count, before: r.before_count, after: r.after_count, rejected: r.rejected_count, src: "run_summary.json"}; }
  else ctx = Object.assign({src: "scores.json (b_context)"}, S.b_context[d]);
  const nSeg = d === "all" ? D.ner.length : S.b_context[d].n;
  $("#scope").innerHTML = '<h2>Kết quả trên ' + (d === "all" ? "cả hai miền" : "miền " + DOM_VI[d]) + ', ' + nSeg + ' đoạn</h2>' +
    '<span class="m">Chấm khớp chính xác (segment_id, start, end, label) bằng bộ chấm T07. Số đọc thẳng từ <code>scores.json</code>.</span>';
  const groups = ["precision","recall","f1"];
  const head = '<thead><tr><th class="l" rowspan="2">Nhãn</th><th rowspan="2">Chuẩn</th>' +
    '<th class="grp" colspan="3">Precision</th><th class="grp" colspan="3">Recall</th><th class="grp f1" colspan="3">F1</th><th class="grp" colspan="2">TP / FP / FN</th></tr><tr>' +
    groups.map(g => '<th class="grp' + (g === "f1" ? " f1" : "") + '">A</th><th' + (g === "f1" ? ' class="f1"' : '') + '>B</th><th' + (g === "f1" ? ' class="f1"' : '') + '>B − A</th>').join("") +
    '<th class="grp">A</th><th>B</th></tr></thead>';
  const row = (name, lab, a, b, cls) => {
    let h = '<tr class="' + (cls || "") + '"><td class="l"><span class="lab" style="display:inline-flex;align-items:center;gap:8px">' + (lab ? '<span class="dot ' + (lab === "CO_QUAN" ? "cq" : "vb") + '"></span>' : '') + name + '</span></td><td>' + a.gold + '</td>';
    groups.forEach(g => {
      const dv = b[g] - a[g], f = g === "f1" ? " f1" : "";
      const bar = (v, col) => g === "f1" ? '<span class="f1bar"><span style="width:' + (v*100).toFixed(2) + '%;background:' + col + '"></span></span>' : '';
      h += '<td class="a grp' + f + '" title="A: ' + a[g] + '">' + f3(a[g]) + bar(a[g], "var(--sysA)") + '</td>' +
           '<td class="b' + f + '" title="B: ' + b[g] + '">' + f3(b[g]) + bar(b[g], "var(--sysB)") + '</td>' +
           '<td class="d ' + deltaCls(dv) + f + '">' + sgn(dv, 3) + '</td>';
    });
    return h + '<td class="cnt grp">' + a.tp + ' / ' + a.fp + ' / ' + a.fn + '</td><td class="cnt">' + b.tp + ' / ' + b.fp + ' / ' + b.fn + '</td></tr>';
  };
  const note = A.micro.gold < 20 ? '<div class="note" style="margin:0 14px 12px"><div><b>Cỡ mẫu nhỏ.</b> ' + DOM_VI[d] + ' chỉ có ' + A.micro.gold + ' thực thể chuẩn, trong đó ' + A.VAN_BAN.gold + ' VAN_BAN. Một thực thể đúng hay sai đã làm F1 của miền này dịch chuyển rõ, nên chỉ đọc như giá trị mô tả.</div></div>' : '';
  $("#scores").innerHTML = '<div class="results"><div class="card">' + note + '<div class="rt-wrap"><table class="rt">' + head + '<tbody>' +
      row("CO_QUAN", "CO_QUAN", A.CO_QUAN, Bv.CO_QUAN) + row("VAN_BAN", "VAN_BAN", A.VAN_BAN, Bv.VAN_BAN) + row("Gộp hai nhãn (micro)", null, A.micro, Bv.micro, "micro") +
    '</tbody></table></div><div class="rt-foot"><span class="k"><i style="background:var(--sysA)"></i>A: chỉ đọc đoạn đích</span><span class="k"><i style="background:var(--sysB)"></i>B: đọc thêm tiêu đề Điều/Mục và câu lân cận</span><span>Rê chuột lên một số để xem giá trị đầy đủ.</span></div></div>' +
    '<div class="card aside"><h3>Đầu vào của B</h3><dl class="kv">' +
      '<dt>Đoạn B có thêm ngữ cảnh</dt><dd>' + ctx.differs + '/' + ctx.n + '</dd>' +
      '<dt>Có tiêu đề Điều/Mục</dt><dd>' + ctx.heading + '</dd>' +
      '<dt>Có câu trước</dt><dd>' + ctx.before + '</dd>' +
      '<dt>Có câu sau</dt><dd>' + ctx.after + '</dd>' +
      '<dt>Span chỉ nằm trong ngữ cảnh, bị loại</dt><dd>' + ctx.rejected + '</dd>' +
    '</dl><hr><dl class="kv">' +
      '<dt>Thời gian suy luận A</dt><dd>' + f3(S.timing.A) + ' s</dd>' +
      '<dt>Thời gian suy luận B</dt><dd>' + f3(S.timing.B) + ' s</dd>' +
      '<dt>Token đầu vào tối đa của A</dt><dd>' + M.run_a.max_input_tokens + '</dd><dt>Token đầu vào tối đa của B</dt><dd>' + M.run_b.max_input_tokens + '</dd></dl>' +
    '<div class="foot">Ngữ cảnh lấy từ <code>' + esc(ctx.src) + '</code>. Thời gian đo một lượt trên cả 120 đoạn (' + esc(M.device) + ', batch ' + esc(M.batch_size) + '), không tách theo miền. Mô hình <code>' + esc(M.checkpoint) + '</code>, ngưỡng ' + esc(M.threshold) + '.</div></div></div>';
}

function nerFiltered(){
  return D.ner.filter(s => (st.dom === "all" || s.dom === st.dom) && (!st.diff || s.diff) &&
    (!st.gold || s.g.length) && (!st.ctx || s.hasCtx) && (!st.q || s.search.includes(st.q)));
}
function renderList(){
  const L = nerFiltered();
  $("#ner-count").textContent = "Hiển thị " + L.length + "/" + D.ner.length + " đoạn";
  if (!L.length) { $("#ner-list").innerHTML = '<div class="empty">Không có đoạn nào khớp bộ lọc.</div>'; $("#ner-detail").innerHTML = ""; return; }
  if (!L.some(s => s.id === st.sel)) st.sel = L[0].id;
  $("#ner-list").innerHTML = L.map(s =>
    '<button class="item" role="option" type="button" data-id="' + esc(s.id) + '" aria-current="' + (s.id === st.sel) + '">' +
    '<div class="top"><span class="dm">' + DOM_SH[s.dom] + '</span><span class="id">' + esc(shortId(s.id)) + '</span><span class="flag">' +
      (s.diff ? '<span class="chip acc">A ≠ B</span>' : '') + '</span></div>' +
    '<div class="meta"><span>Chuẩn <b>' + s.g.length + '</b></span>' +
    '<span>A <span class="tick">✓' + s.aTP + '</span> <span class="cross">✗' + s.aFP + '</span></span>' +
    '<span>B <span class="tick">✓' + s.bTP + '</span> <span class="cross">✗' + s.bFP + '</span></span>' +
    (s.hasCtx ? '<span class="cx" title="B có đọc thêm ngữ cảnh">ngữ cảnh</span>' : '') + '</div></button>').join("");
  renderDetail();
}
$("#ner-list").addEventListener("click", e => {
  const b = e.target.closest(".item"); if (!b) return;
  st.sel = b.dataset.id;
  $("#ner-list").querySelectorAll(".item").forEach(x => x.setAttribute("aria-current", x === b));
  renderDetail();
});
function moveSel(listEl, getter, setter, render, dir){
  const items = [...listEl.querySelectorAll(".item")];
  const i = items.findIndex(x => x.dataset.id === getter());
  const n = items[Math.max(0, Math.min(items.length-1, i + dir))];
  if (!n) return;
  setter(n.dataset.id);
  items.forEach(x => x.setAttribute("aria-current", x === n));
  n.scrollIntoView({block:"nearest"});
  render();
}
document.addEventListener("keydown", e => {
  if (e.target.matches("input,textarea")) return;
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  const dir = e.key === "ArrowDown" ? 1 : -1;
  if ($("#p-ner").classList.contains("on")) moveSel($("#ner-list"), () => st.sel, v => st.sel = v, renderDetail, dir);
  else moveSel($("#hy-list"), () => hs.sel, v => hs.sel = v, renderHy, dir);
  e.preventDefault();
});

function spanTip(seg, e, layer){
  const t = seg.text.slice(e.s, e.e);
  const inG = seg.gs.has(key(e));
  let st2 = layer === "g" ? "Nhãn chuẩn" : (inG ? "<span style='color:#7fd79f'>TP: khớp chính xác nhãn chuẩn</span>" : "<span style='color:#f3a19b'>FP · không khớp chính xác</span>");
  return "<b>" + esc(t) + "</b><br>" + e.l + " · [" + e.s + ", " + e.e + ")<br>" + st2 + (e.p != null ? "<br>Điểm tin cậy: " + f3(e.p) : "");
}
function laneSpans(seg, layer){
  const arr = seg[layer];
  return arr.map(e => {
    const k = key(e), inG = seg.gs.has(k);
    let cls = e.l, badge = "";
    if (layer === "g") {
      badge = '<sup class="bd ' + (seg.as.has(k) ? "ok" : "miss") + '" data-tip="' + esc(seg.as.has(k) ? "A bắt đúng" : "A bỏ lỡ (FN)") + '">A</sup>' +
              '<sup class="bd ' + (seg.bs.has(k) ? "ok" : "miss") + '" data-tip="' + esc(seg.bs.has(k) ? "B bắt đúng" : "B bỏ lỡ (FN)") + '">B</sup>';
    } else {
      if (!inG) cls += " fp";
      badge = '<sup class="bd ' + (inG ? "ok" : "no") + '">' + (inG ? "✓" : "✗") + '</sup>';
    }
    return {s:e.s, e:e.e, cls, grp:"n" + k.replace(/:/g,"_"), tip: spanTip(seg, e, layer), badge};
  });
}
function renderDetail(){
  const seg = D.ner.find(s => s.id === st.sel);
  if (!seg) { $("#ner-detail").innerHTML = ""; return; }
  const lane = (who, sub, color, layer) =>
    '<div class="lane"><div class="who"><b><i style="background:' + color + '"></i>' + who + '</b><span>' + sub + '</span></div>' +
    '<div class="legal">' + renderSpans(seg.text, laneSpans(seg, layer)) +
    (seg[layer].length ? "" : '<div class="noent">Không có span nào.</div>') + '</div></div>';

  // bảng thực thể hợp nhất
  const all = new Map();
  [["g",seg.g],["a",seg.a],["b",seg.b]].forEach(([w,arr]) => arr.forEach(e => {
    const k = key(e); if (!all.has(k)) all.set(k, {e, g:null, a:null, b:null});
    all.get(k)[w] = e;
  }));
  const rows = [...all.values()].sort((x,y) => x.e.s - y.e.s || x.e.e - y.e.e);
  const cell = (r, w) => {
    const x = r[w];
    if (x) return r.g ? '<span class="chip good">TP</span>' + (x.p != null ? ' <span class="muted">' + f2(x.p) + '</span>' : '')
                      : '<span class="chip bad">FP</span>' + (x.p != null ? ' <span class="muted">' + f2(x.p) + '</span>' : '');
    return r.g ? '<span class="chip warn">FN</span>' : '<span class="faint">—</span>';
  };
  const tbl = rows.length ? '<table class="t"><thead><tr><th>Cụm</th><th>Nhãn</th><th>Vị trí</th><th>Chuẩn</th><th>A</th><th>B</th></tr></thead><tbody>' +
    rows.map(r => '<tr data-grp="n' + key(r.e).replace(/:/g,"_") + '"><td style="font-family:var(--doc);font-size:14px">' + esc(seg.text.slice(r.e.s, r.e.e)) + '</td>' +
      '<td><span class="chip ' + (r.e.l === "CO_QUAN" ? "cq" : "vb") + '">' + r.e.l + '</span></td>' +
      '<td class="num">[' + r.e.s + ', ' + r.e.e + ')</td><td>' + (r.g ? '<span class="tick">✓</span>' : '<span class="faint">—</span>') + '</td>' +
      '<td>' + cell(r,"a") + '</td><td>' + cell(r,"b") + '</td></tr>').join("") + '</tbody></table>'
    : '<div class="muted" style="padding:4px 0 6px">Đoạn này không có thực thể chuẩn, và cả A lẫn B đều không trả span.</div>';

  // khung ngữ cảnh B
  const c = seg.ctx;
  let ctxHtml;
  if (!seg.hasCtx) {
    ctxHtml = '<div class="ctxblk"><div class="cb target"><div class="lab">Đoạn đích</div><div class="tx muted" style="font-size:13px">Đoạn này không có tiêu đề Điều/Mục hợp lệ nên B đọc đúng đoạn đích như A (đầu vào B trùng A). <span class="faint mono">target_window [' + c.win[0] + ', ' + c.win[1] + ')</span></div></div></div>';
  } else {
    const parts = [];
    if (c.heading) parts.push({k:"heading", lab:"Tiêu đề Điều/Mục", t:c.heading});
    if (c.before) parts.push({k:"before", lab:"Câu trước", id:c.before.segment_id, t:c.before.text});
    parts.push({k:"target", lab:"Đoạn đích", t:seg.text});
    if (c.after) parts.push({k:"after", lab:"Câu sau", id:c.after.segment_id, t:c.after.text});
    let off = 0;
    parts.forEach(p => { p.off = off; off += p.t.length + 2; });
    ctxHtml = '<div class="ctxblk">' + parts.map(p => {
      let spans;
      if (p.k === "target") spans = seg.b.map(e => ({s:e.s, e:e.e, cls:e.l + (seg.gs.has(key(e)) ? "" : " fp"), grp:"n"+key(e).replace(/:/g,"_"), tip: spanTip(seg, e, "b") + "<br><i>B giữ vì nằm trong đoạn đích</i>"}));
      else spans = c.rej.filter(r => r.s >= p.off && r.e <= p.off + p.t.length).map(r => ({s:r.s-p.off, e:r.e-p.off, cls:"rej", grp:"r"+r.s, tip:"<b>" + esc(r.t) + "</b><br>" + r.l + " · điểm " + f3(r.p) + "<br>Bị loại: <code>" + esc(r.why) + "</code> (span chỉ nằm trong ngữ cảnh)"}));
      return '<div class="cb ' + p.k + '"><div class="lab">' + p.lab + (p.id ? '<small>' + esc(shortId(p.id)) + '</small>' : '') + '</div><div class="tx legal small">' + renderSpans(p.t, spans) + '</div></div>';
    }).join("") + '</div>';
  }
  const ctxSub = seg.hasCtx
    ? '<span class="muted" style="font-weight:500;font-size:12px">B trả ' + (c.raw == null ? "?" : c.raw) + ' span thô, loại ' + c.rej.length + ' span chỉ nằm trong ngữ cảnh, giữ ' + seg.b.length + ' span trong đoạn đích · target_window [' + c.win[0] + ', ' + c.win[1] + ')</span>'
    : '';

  const inHy = D.hy.some(h => h.id === seg.id);
  $("#ner-detail").innerHTML =
    '<div class="card"><div class="dh"><h3>' + esc(seg.id) + '</h3>' +
      '<span class="chip">' + DOM_VI[seg.dom] + '</span><span class="chip">kind: ' + esc(seg.kind) + '</span>' +
      (seg.diff ? '<span class="chip acc">A ≠ B</span>' : '<span class="chip">A = B</span>') +
      (inHy ? '<button type="button" class="jumpbtn" data-jump-hy="' + esc(seg.id) + '">Xem ở demo Hy-MT2 →</button>' : '') +
      '<span class="chip" style="margin-left:auto">A: TP ' + seg.aTP + ', FP ' + seg.aFP + ', FN ' + seg.aFN + '</span>' +
      '<span class="chip">B: TP ' + seg.bTP + ', FP ' + seg.bFP + ', FN ' + seg.bFN + '</span></div>' +
    '<div class="legend"><span class="sw"><span class="dot cq"></span>CO_QUAN</span><span class="sw"><span class="dot vb"></span>VAN_BAN</span>' +
      '<span class="sw"><sup class="bd ok">✓</sup> khớp chính xác nhãn chuẩn</span><span class="sw"><sup class="bd no">✗</sup> nền sọc: FP</span>' +
      '<span class="sw"><sup class="bd ok">A</sup><sup class="bd miss">B</sup> trên nhãn chuẩn: hệ nào bắt đúng</span><span class="sw faint">Rê chuột lên span để xem chi tiết và span tương ứng ở các lớp khác.</span></div>' +
    '<div class="lanes">' +
      lane("Nhãn chuẩn", "test120_reviewed", "var(--ink2)", "g") +
      lane("A", "chỉ đọc đoạn đích", "var(--sysA)", "a") +
      lane("B", "đọc thêm tiêu đề &amp; câu lân cận", "var(--sysB)", "b") +
    '</div>' +
    '<div class="subh">Thực thể theo lớp <span class="muted" style="font-weight:500">(khớp chính xác start, end, label)</span></div><div class="tblwrap">' + tbl + '</div></div>' +
    '<div class="card"><div class="subh">Ngữ cảnh B đọc thêm <span class="muted" style="font-weight:500">từ context_audit.jsonl</span> ' + ctxSub + '</div>' + ctxHtml + '</div>';
}
// highlight theo hàng bảng
$("#ner-detail").addEventListener("mouseover", e => {
  const tr = e.target.closest("tr[data-grp]");
  if (!tr) return;
  const g = tr.getAttribute("data-grp");
  document.querySelectorAll(".hl").forEach(x => x.classList.remove("hl"));
  document.querySelectorAll('mark[data-grp="'+g+'"]').forEach(x => x.classList.add("hl"));
  tr.classList.add("hov");
});
$("#ner-detail").addEventListener("mouseout", e => {
  const tr = e.target.closest("tr[data-grp]");
  if (!tr || (e.relatedTarget && tr.contains(e.relatedTarget))) return;
  tr.classList.remove("hov");
  document.querySelectorAll(".hl").forEach(x => x.classList.remove("hl"));
});

/* ================== TAB 2: Hy-MT2 ================== */
const T = D.tong;
const DEC = {
  accepted_retranslation: ["Nhận bản dịch lại", "good"],
  rejected_fallback: ["Cổng loại, giữ bản gốc", "bad"],
  skipped_baseline_ok: ["Không dịch lại: gốc đã thỏa gợi ý", ""],
  skipped_no_hints: ["Không dịch lại: không có gợi ý", ""]
};
const EVAL = {
  dung: ["Quyết định đúng", "good"], nhan_nham: ["Nhận nhầm", "bad"], loai_nham: ["Loại nhầm", "bad"],
  bo_lo: ["Bỏ lỡ (B không gợi ý)", "warn"], khong_kich_hoat_dung: ["Không kích hoạt: đúng", "good"]
};
const GROUP = {loi_ro_B_bat_duoc:"lỗi rõ, B bắt được", bien_the_B_bat_duoc:"biến thể, B bắt được", loi_ro_B_bo_sot:"lỗi rõ, B bỏ sót", doi_chung:"đối chứng"};
const REASON = {
  glossary_exact:"Khớp nguyên văn bảng thuật ngữ T22", glossary_exact_after_title_strip:"Khớp bảng T22 sau khi cắt chức danh",
  compound_split_all_matched:"Tách cụm ghép, mọi phần đều khớp bảng T22", doc_code_extracted:"Trích được số hiệu văn bản",
  not_in_glossary:"Không có trong bảng T22", no_doc_code:"Không có số hiệu văn bản", van_ban_disabled_for_domain:"VAN_BAN bị tắt ở miền này"
};
const SKIP = {baseline_already_satisfies_all_hints:"Bản gốc đã thỏa mọi gợi ý, không cần dịch lại", no_valid_hints_after_filter:"Sau bộ lọc không còn gợi ý hợp lệ"};
const CHECK = {
  non_empty:"Không rỗng", clean_eos:"Kết thúc sạch (EOS)", no_leaked_markers:"Không lộ ký hiệu prompt", no_repetition_loop:"Không lặp vòng",
  target_entity_fixed:"Thực thể đích đã đúng gợi ý", no_hint_regression:"Không làm hỏng gợi ý đã đúng", doc_codes_preserved:"Giữ số hiệu văn bản",
  numbers_preserved:"Giữ các con số", leading_marker_preserved:"Giữ ký hiệu đầu dòng", length_ratio_ok:"Tỉ lệ độ dài hợp lệ",
  no_new_vietnamese_residue:"Không sót thêm tiếng Việt"
};
const KQ = {giu_nguyen:"giữ nguyên", sua_duoc:"sửa được", chuan_hoa:"chuẩn hóa", doi_dien_dat:"đổi diễn đạt", van_sai:"vẫn sai"};
const DG = {dung:["đúng","good"], sai:["sai","bad"], bien_the:["biến thể","warn"]};
const EXAMPLES = D.examples;
const hs = {sel: null};
const findHy = sfx => D.hy.find(h => h.id === sfx || h.id.endsWith("/" + sfx));

const DECCLS = {accepted_retranslation:"d-acc", rejected_fallback:"d-rej", skipped_baseline_ok:"d-ok", skipped_no_hints:"d-nohint"};
const EVCLS = {dung:"e-good", khong_kich_hoat_dung:"e-good", nhan_nham:"e-bad", loai_nham:"e-bad", bo_lo:"e-warn"};
function renderHyTop(){
  const k = T.kich_hoat, q = T.quyet_dinh_t24, dq = T.danh_gia_quyet_dinh;
  const cq = T.co_quan_luot, dl = T.doan_co_loi_ro, vb = T.van_ban_luot, lk = T.loi_khac_moi;
  const cells = D.hy.map(h => {
    const d = DEC[h.decision] || [h.decision], ev = EVAL[h.t25.danh_gia_quyet_dinh] || [h.t25.danh_gia_quyet_dinh];
    const tipTxt = "<b>#" + h.stt + " " + esc(h.id) + "</b><br>T24: " + esc(d[0]) + "<br>T25: " + esc(ev[0]);
    return '<button type="button" class="cell ' + (DECCLS[h.decision] || "") + '" data-id="' + esc(h.id) + '" aria-label="Đoạn ' + h.stt + ', ' + esc(shortId(h.id)) + ': ' + esc(d[0]) + ', ' + esc(ev[0]) + '" data-tip="' + esc(tipTxt) + '"><span class="no">' + h.stt + '</span><span class="ev ' + (EVCLS[h.t25.danh_gia_quyet_dinh] || "") + '"></span></button>';
  }).join("");
  const key2 = (sw, label, n) => '<div class="k">' + sw + '<span>' + label + '</span><span class="n">' + n + '</span></div>';
  const fs = M.t24_filter;
  const filt = fs ? '<table class="t" style="margin-top:16px"><thead><tr><th>Bộ lọc span B</th><th style="text-align:right">Span thô</th><th style="text-align:right">Giữ</th><th>Loại và lý do</th></tr></thead><tbody>' +
    LAB.map(l => '<tr><td><span class="chip ' + (l === "CO_QUAN" ? "cq" : "vb") + '">' + l + '</span></td><td class="num" style="text-align:right">' + (fs.raw_pred_b_spans_by_label[l] || 0) + '</td><td class="num" style="text-align:right">' + (fs.accepted_spans_by_label[l] || 0) + '</td><td style="font-size:12.5px">' +
      Object.entries(fs.rejected_spans_by_reason).filter(([r]) => r.startsWith(l + ":")).map(([r, v]) => v + ': ' + esc(REASON[r.split(":")[1]] || r)).join("<br>") + '</td></tr>').join("") + '</tbody></table>' : '';
  const remain = D.hy.filter(h => +h.t25.sai_ro_truoc > 0 && +h.t25.van_sai > 0 && h.attempts === 0).length;
  $("#hysum").innerHTML =
    '<div><h3>' + T.so_doan + ' đoạn qua pipeline T24</h3>' +
      '<p class="lead">' + k.tong + ' đoạn được dịch lại (' + DOM_VI.Bat_dong_san + ' ' + k.Bat_dong_san + ', ' + DOM_VI.Thu_tuc_to_tung + ' ' + k.Thu_tuc_to_tung + '). ' + q.accepted_retranslation + ' đoạn nhận bản mới, ' + q.rejected_fallback + ' đoạn bị cổng loại. Mỗi ô là một đoạn; bấm để xem chi tiết.</p>' +
      '<div class="strip" role="group" aria-label="20 đoạn demo">' + cells + '</div>' +
      '<div class="keys"><h4>Ô: quyết định của T24</h4>' +
        key2('<span class="sq" style="background:var(--accent);box-shadow:none"></span>', "Dịch lại, nhận bản mới", q.accepted_retranslation) +
        key2('<span class="sq" style="background:var(--surface);box-shadow:inset 0 0 0 2px var(--bad)"></span>', "Dịch lại, cổng loại", q.rejected_fallback) +
        key2('<span class="sq" style="background:repeating-linear-gradient(135deg,var(--sunk) 0 3px,var(--rule) 3px 5px)"></span>', "Không có gợi ý hợp lệ", q.skipped_no_hints) +
        key2('<span class="sq" style="background:var(--sunk)"></span>', "Bản gốc đã thỏa gợi ý", q.skipped_baseline_ok) +
        '<h4>Vạch dưới ô: đánh giá của T25</h4>' +
        key2('<span class="bar5" style="background:var(--good)"></span>', "Quyết định đúng, có kích hoạt", dq.dung) +
        key2('<span class="bar5" style="background:var(--good)"></span>', "Đúng khi không kích hoạt", dq.khong_kich_hoat_dung) +
        key2('<span class="bar5" style="background:var(--bad)"></span>', "Nhận nhầm hoặc loại nhầm", dq.nhan_nham + " + " + dq.loai_nham) +
        key2('<span class="bar5" style="background:var(--warn)"></span>', "Bỏ lỡ vì B không gợi ý", dq.bo_lo) +
      '</div>' + filt + '</div>' +
    '<div><h3>Kết quả chấm độc lập T25</h3><p class="lead">Số đọc từ <code>tong_hop.json</code>.</p><table class="findings"><tbody>' +
      '<tr><td class="v">' + dl.sua_het + '<small>/' + dl.tong + '</small></td><td>Đoạn có lỗi rõ được sửa hết<span class="s">' + (dl.tong - dl.sua_het) + ' đoạn còn lỗi; ' + remain + ' trong số đó không được dịch lại vì B không trả span CO_QUAN.</span></td></tr>' +
      '<tr><td class="v">' + cq.ket_qua.sua_duoc + '<small>/' + cq.goc.sai + '</small></td><td>Lượt CO_QUAN sai rõ được sửa<span class="s">Trên ' + cq.tong + ' lượt CO_QUAN. ' + cq.ket_qua.chuan_hoa + ' lượt biến thể được chuẩn hóa, không tính là sửa lỗi.</span></td></tr>' +
      '<tr><td class="v">' + T.loi_thuc_the_moi + '</td><td>Lỗi thực thể mới<span class="s">Không lượt tên cơ quan đúng hay biến thể nào bị làm hỏng.</span></td></tr>' +
      '<tr><td class="v">' + vb.ket_qua.giu_nguyen + '<small>/' + vb.tong + '</small></td><td>Số hiệu VAN_BAN giữ nguyên</td></tr>' +
      '<tr><td class="v">' + esc(T.quyet_dinh_dung_tren_doan_kich_hoat) + '</td><td>Quyết định đúng của cổng trên đoạn kích hoạt<span class="s">' + dq.nhan_nham + ' nhận nhầm, ' + dq.loai_nham + ' loại nhầm.</span></td></tr>' +
      '<tr><td class="v">' + lk.so_doan + '</td><td>Đoạn phát sinh lỗi mới ngoài thực thể<span class="s">' + lk.nang + ' lỗi nặng, ' + lk.nhe + ' lỗi nhẹ.</span></td></tr>' +
    '</tbody></table>' +
    '<div class="note"><div><b>Ranh giới khi trích dẫn.</b> ' + q.accepted_retranslation + ' là số đoạn nhận bản dịch mới, không phải số đoạn được sửa. Không ghi "sửa được ' + q.accepted_retranslation + ' đoạn"; số đoạn sửa hết lỗi là ' + dl.sua_het + '/' + dl.tong + '.</div></div></div>';

  const w = n => (n / cq.tong * 100).toFixed(3) + "%";
  const seg = (n, cls, lab) => n ? '<span class="' + cls + '" style="width:' + w(n) + '" data-tip="' + lab + ': ' + n + ' lượt">' + n + '</span>' : '';
  const alt = T.neu_cong_quyet_dinh_nhu_danh_gia_nguoi;
  $("#cqchart").innerHTML =
    '<h3>' + cq.tong + ' lượt CO_QUAN trước và sau dịch lại</h3>' +
    '<div class="stackrow"><span class="k">Bản gốc</span><div class="stack">' + seg(cq.goc.dung,"s-ok","Đúng") + seg(cq.goc.bien_the,"s-var","Biến thể") + seg(cq.goc.sai,"s-bad","Sai rõ") + '</div></div>' +
    '<div class="stackrow"><span class="k">Bản cuối</span><div class="stack">' + seg(cq.cuoi.dung,"s-ok","Đúng") + seg(cq.cuoi.bien_the || 0,"s-var","Biến thể") + seg(cq.cuoi.sai,"s-bad","Sai rõ") + '</div></div>' +
    '<div class="rt-foot" style="padding:6px 0 0;border:0"><span class="k"><i style="background:var(--good)"></i>đúng</span><span class="k"><i style="background:var(--warn)"></i>biến thể, chưa theo tên chính thức T22</span><span class="k"><i style="background:var(--bad)"></i>sai rõ</span></div>' +
    '<div class="kq">' + Object.entries(cq.ket_qua).map(([k2,v]) => '<span class="chip ' + (k2 === "sua_duoc" ? "good" : k2 === "van_sai" ? "bad" : "") + '">' + (KQ[k2] || k2) + ': ' + v + '</span>').join("") + '</div>' +
    (alt ? '<p class="alt">Nếu cổng quyết định như người chấm (' + esc(alt.mo_ta) + '): vẫn sửa ' + alt.co_quan_sua_duoc + ' lượt, lỗi mới nặng ' + alt.loi_khac_moi_nang + ', nhẹ ' + alt.loi_khac_moi_nhe + '.</p>' : '');

  $("#examples").innerHTML = '<h3>Bốn ví dụ tiêu biểu</h3><div class="exlist">' + EXAMPLES.map(x => {
      const h = findHy(x.id);
      return '<button class="ex" type="button" data-id="' + esc(h ? h.id : "") + '"><span class="k">' + esc(x.k) + '</span><span class="id">' + esc(shortId(x.id)) + '</span><span class="d">Nhận xét T25: ' + esc(x.d) + '</span></button>';
    }).join("") + '</div>';
}
$("#hysum").addEventListener("click", e => {
  const b = e.target.closest(".cell"); if (!b) return;
  hs.sel = b.dataset.id; renderHyList(); renderHy();
  $("#hy-detail").scrollIntoView({behavior:"smooth", block:"start"});
});
$("#examples").addEventListener("click", e => {
  const b = e.target.closest(".ex"); if (!b || !b.dataset.id) return;
  hs.sel = b.dataset.id; renderHyList(); renderHy();
  $("#hy-detail").scrollIntoView({behavior:"smooth", block:"start"});
});

function renderHyList(){
  $("#hy-list").innerHTML = D.hy.map(h => {
    const d = DEC[h.decision] || [h.decision, ""], ev = EVAL[h.t25.danh_gia_quyet_dinh] || [h.t25.danh_gia_quyet_dinh, ""];
    const sr = +h.t25.sai_ro_truoc, vs = +h.t25.van_sai;
    return '<button class="item" role="option" type="button" data-id="' + esc(h.id) + '" aria-current="' + (h.id === hs.sel) + '">' +
      '<div class="top"><span class="faint" style="font-size:11.5px;width:18px;text-align:right">' + h.stt + '</span><span class="dm">' + DOM_SH[h.dom] + '</span><span class="id">' + esc(shortId(h.id)) + '</span>' +
      (sr ? '<span class="flag" style="color:' + (vs ? "var(--bad)" : "var(--good)") + '" title="Lượt CO_QUAN sai rõ, trước và sau">lỗi ' + sr + ' → ' + vs + '</span>' : '') + '</div>' +
      '<div class="meta"><span class="st ' + d[1] + '">' + d[0] + '</span><span class="st ' + ev[1] + '">T25: ' + ev[0].charAt(0).toLowerCase() + ev[0].slice(1) + '</span></div></button>';
  }).join("");
  $("#examples").querySelectorAll(".ex").forEach(x => x.setAttribute("aria-current", x.dataset.id === hs.sel));
  $("#hysum").querySelectorAll(".cell").forEach(x => x.setAttribute("aria-current", x.dataset.id === hs.sel));
}
$("#hy-list").addEventListener("click", e => {
  const b = e.target.closest(".item"); if (!b) return;
  hs.sel = b.dataset.id; renderHyList(); renderHy();
});

function tokenize(s){ return s.match(/\s+|[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu) || []; }
function termRanges(s, terms){
  const r = [], sl = s.toLowerCase();
  terms.filter(Boolean).forEach(x => {
    const xl = x.toLowerCase();
    let k = sl.indexOf(xl);
    while (k >= 0) { r.push([k, k + xl.length]); k = sl.indexOf(xl, k + 1); }
  });
  return r;
}
function diff(a, b, terms){
  const A = tokenize(a), B = tokenize(b), n = A.length, m = B.length;
  const dp = new Uint16Array((n+1)*(m+1));
  for (let i = n-1; i >= 0; i--) for (let j = m-1; j >= 0; j--)
    dp[i*(m+1)+j] = A[i] === B[j] ? dp[(i+1)*(m+1)+j+1] + 1 : Math.max(dp[(i+1)*(m+1)+j], dp[i*(m+1)+j+1]);
  let ops = []; let i = 0, j = 0;
  while (i < n && j < m) {
    if (A[i] === B[j]) { ops.push(["=", A[i]]); i++; j++; }
    else if (dp[(i+1)*(m+1)+j] >= dp[i*(m+1)+j+1]) { ops.push(["-", A[i]]); i++; }
    else { ops.push(["+", B[j]]); j++; }
  }
  while (i < n) ops.push(["-", A[i++]]);
  while (j < m) ops.push(["+", B[j++]]);
  // khoảng trắng kẹp giữa hai thay đổi thì tính vào thay đổi để cụm đổi liền mạch
  const isCh = o => o && o[0] !== "=";
  ops = ops.flatMap((o, k) => (o[0] === "=" && /^\s+$/.test(o[1]) && isCh(ops[k-1]) && isCh(ops[k+1])) ? [["-", o[1]], ["+", o[1]]] : [o]);
  const tr = termRanges(b, terms || []);
  const build = (side, keep, tag) => {
    let html = "", cur = null, buf = "", pos = 0, runs = 0;
    const flush = () => {
      if (!buf) return;
      const [ch, term] = cur;
      let x = esc(buf);
      if (term) x = '<span class="termhl">' + x + '</span>';
      if (ch) { x = '<' + tag + ' class="df">' + x + '</' + tag + '>'; runs++; }
      html += x; buf = "";
    };
    ops.forEach(([op, tok]) => {
      if (op !== "=" && op !== keep) return;
      const ch = op !== "=";
      const term = side === "R" && tr.some(([s, e]) => pos < e && pos + tok.length > s);
      if (!cur || cur[0] !== ch || cur[1] !== term) { flush(); cur = [ch, term]; }
      buf += tok; pos += tok.length;
    });
    flush();
    return {html, runs};
  };
  const L = build("L", "-", "del"), R = build("R", "+", "ins");
  return {left: L.html, right: R.html, changes: L.runs + R.runs};
}

function renderHy(){
  const h = D.hy.find(x => x.id === hs.sel);
  if (!h) { $("#hy-detail").innerHTML = ""; return; }
  const d = DEC[h.decision] || [h.decision,""], t25 = h.t25, ev = EVAL[t25.danh_gia_quyet_dinh] || [t25.danh_gia_quyet_dinh,""];
  const retrans = h.attempts > 0;
  const step = (n, title, src, body, off) =>
    '<div class="step"><div class="rail"><span class="sn' + (off ? " off" : "") + '">' + n + '</span><span class="ln"></span></div><div class="body"><h4>' + title + (src ? '<span class="src">' + src + '</span>' : '') + '</h4>' + body + '</div></div>';

  // 1. câu gốc
  const spans1 = h.spans.map((sd, i) => ({s:sd.start, e:sd.end, cls:sd.label + (sd.status === "accepted" ? "" : " rej"), grp:"h"+i,
    tip:"<b>" + esc(sd.raw_text) + "</b><br>" + sd.label + " · span B thô #" + (i+1) + "<br>" + (sd.status === "accepted" ? "Giữ" : "Loại") + ": " + esc(REASON[sd.reason] || sd.reason)}));
  const s1 = '<div class="legal">' + renderSpans(h.text, spans1) + '</div>' +
    '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:10px"><span class="chip">' + DOM_VI[h.dom] + '</span><span class="chip">Nhóm T22: ' + esc(GROUP[h.group] || h.group) + '</span>' +
    '<span class="chip ' + (h.suspect === "co" ? "warn" : "") + '">T22 nghi bản Hy-MT2 sai: ' + (h.suspect === "co" ? "có" : "không") + '</span></div>' +
    (h.note ? '<div class="quote">Ghi chú T22: ' + esc(h.note) + '</div>' : '');

  // 2. span thô và lọc
  const s2 = (h.spans.length ? '<table class="t"><thead><tr><th>#</th><th>Span B thô</th><th>Nhãn</th><th>Quyết định lọc</th><th>Gợi ý phát ra (vi → en)</th></tr></thead><tbody>' +
    h.spans.map((sd, i) => '<tr data-grp="h' + i + '"><td class="num">' + (i+1) + '</td><td style="font-family:var(--doc);font-size:14px">' + esc(sd.raw_text) +
      (sd.stripped_titles && sd.stripped_titles.length ? '<div class="muted" style="font-size:12px;font-family:var(--sans)">cắt chức danh: <s>' + esc(sd.stripped_titles.join(", ")) + '</s></div>' : '') + '</td>' +
      '<td><span class="chip ' + (sd.label === "CO_QUAN" ? "cq" : "vb") + '">' + sd.label + '</span></td>' +
      '<td><span class="chip ' + (sd.status === "accepted" ? "good" : "bad") + '">' + (sd.status === "accepted" ? "giữ" : "loại") + '</span><div class="muted" style="font-size:12px;margin-top:3px">' + esc(REASON[sd.reason] || sd.reason) + ' <code class="faint">' + esc(sd.reason) + '</code></div></td>' +
      '<td style="font-size:12.5px">' + ((sd.emitted || []).map(x => esc(x.vi) + ' → <b>' + esc(x.en) + '</b>').join("<br>") || '<span class="faint">—</span>') + '</td></tr>').join("") + '</tbody></table>'
    : '<div class="note"><b>B không trả span nào</b> cho đoạn này nên không có gợi ý để dịch lại.</div>') +
    '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:10px"><span class="chip">' + h.raw_n + ' span thô</span><span class="chip good">' + h.accepted.length + ' gợi ý hợp lệ</span>' +
    '<span class="chip ' + (h.unsat.length ? "warn" : "") + '">' + h.unsat.length + ' gợi ý bản gốc chưa thỏa</span>' +
    '<span class="chip ' + (h.should ? "acc" : "") + '">' + (h.should ? "kích hoạt dịch lại" : "không dịch lại: " + esc(SKIP[h.skip] || h.skip)) + '</span></div>';

  // 3. prompt
  let s3;
  if (h.prompt) {
    const hintVi = h.prompt_hints.map(x => x.vi);
    let p = esc(h.prompt).split("\n").map(line => hintVi.some(v => line.startsWith(esc(v) + " translates to")) ? '<span class="hint">' + line + '</span>' : line).join("\n");
    s3 = '<pre class="prompt">' + p + '</pre>' + (h.gen ? '<div class="mini" style="margin-top:10px">' +
      '<div>Token prompt<b>' + h.gen.prompt_tokens + '</b></div><div>Token đầu ra<b>' + h.gen.output_tokens + ' / ' + h.gen.max_new_tokens + '</b></div>' +
      '<div>Thời gian<b>' + f3(h.gen.seconds) + ' s</b></div><div>Kết thúc EOS<b>' + (h.gen.eos ? "có" : "không") + '</b></div><div>Số lần thử<b>' + h.attempts + '</b></div></div>' : '');
  } else {
    s3 = '<div class="muted">Không gọi mô hình: ' + esc(SKIP[h.skip] || h.skip) + '. Bản cuối giữ nguyên bản dịch gốc.</div>';
  }

  // 4. so sánh
  const terms = h.prompt_hints.map(x => x.en);
  let s4;
  if (h.base === h.final && !(retrans && h.cand && h.cand !== h.base)) {
    s4 = '<div class="cmp three"><div class="col"><div class="h">Bản gốc = bản cuối (không đổi)</div><div class="x">' + esc(h.base) + '</div></div></div>';
  } else {
    const df = diff(h.base, h.final, terms);
    s4 = (h.base !== h.final ? '<div class="cmp"><div class="col"><div class="h">Bản gốc <span class="faint">baseline_en</span></div><div class="x">' + df.left + '</div></div>' +
      '<div class="col"><div class="h">Bản cuối <span class="faint">final_en</span><span class="chip good" style="margin-left:auto">' + df.changes + ' chỗ thay đổi</span></div><div class="x">' + df.right + '</div></div></div>' : '');
    if (h.cand && h.cand !== h.final) {
      const dc = diff(h.base, h.cand, terms);
      s4 += '<div class="cmp" style="margin-top:10px"><div class="col"><div class="h">Bản gốc = bản cuối <span class="faint">được giữ</span></div><div class="x">' + dc.left + '</div></div>' +
        '<div class="col"><div class="h">Bản ứng viên <span class="faint">candidate_en</span><span class="chip bad" style="margin-left:auto">bị cổng loại</span></div><div class="x">' + dc.right + '</div></div></div>';
    }
  }
  s4 += '<div class="legend" style="padding:8px 0 0;border:0"><span class="sw"><del class="df">bị bỏ</del></span><span class="sw"><ins class="df">được thêm</ins></span><span class="sw"><span class="termhl">thuật ngữ gợi ý</span></span>' +
    (h.align ? '<span class="sw chip warn">Ghi chú căn chỉnh: ' + esc(h.align) + '</span>' : '') + '</div>';

  // 5. cổng & T25
  let gate;
  if (h.val) {
    gate = '<div class="verdict"><span class="chip ' + (h.val.accepted ? "good" : "bad") + '">Cổng: ' + (h.val.accepted ? "đạt" : "không đạt") + '</span>' +
      (h.val.failures.length ? '<span class="chip bad">lỗi: ' + h.val.failures.map(esc).join(", ") + '</span>' : '') +
      '<span class="chip">tỉ lệ độ dài ' + f3(h.val.length_ratio) + '</span><span class="chip ' + d[1] + '">' + d[0] + '</span></div>' +
      '<div class="gates">' + Object.entries(h.val.checks).map(([k2, v]) => '<div class="gate ' + (v ? "p" : "f") + '"><span class="ic">' + (v ? "✓" : "✗") + '</span>' + esc(CHECK[k2] || k2) + '</div>').join("") + '</div>';
  } else {
    gate = '<div class="verdict"><span class="chip">Cổng không chạy (không dịch lại)</span><span class="chip ' + d[1] + '">' + d[0] + '</span></div>';
  }
  const errs = (t25.loi_khac_moi_chi_tiet || "").split(" | ").filter(Boolean);
  const entTbl = h.ents.length ? '<table class="t" style="margin-top:10px"><thead><tr><th>Lượt</th><th>Thực thể (vi)</th><th>Bản gốc</th><th>Bản cuối</th><th>Tham chiếu VLSP</th><th>Kết quả</th></tr></thead><tbody>' +
    h.ents.map(r => {
      const g0 = DG[r.danh_gia_goc] || [r.danh_gia_goc,""], g1 = DG[r.danh_gia_cuoi] || [r.danh_gia_cuoi,""];
      return '<tr><td class="num">' + esc(r.luot) + ' <span class="chip ' + (r.nhan === "CO_QUAN" ? "cq" : "vb") + '" style="font-size:10.5px">' + esc(r.nhan) + '</span></td>' +
        '<td style="font-family:var(--doc)">' + esc(r.thuc_the_vi) + '</td>' +
        '<td>' + esc(r.ban_goc_en) + '<div><span class="chip ' + g0[1] + '">' + g0[0] + '</span></div></td>' +
        '<td>' + esc(r.ban_cuoi_en) + '<div><span class="chip ' + g1[1] + '">' + g1[0] + '</span></div></td>' +
        '<td class="muted">' + esc(r.tham_chieu_vlsp) + '</td>' +
        '<td><span class="chip ' + (r.ket_qua === "sua_duoc" ? "good" : r.ket_qua === "van_sai" ? "bad" : "") + '">' + esc(KQ[r.ket_qua] || r.ket_qua) + '</span>' + (r.ghi_chu ? '<div class="muted" style="font-size:11.5px;margin-top:3px">' + esc(r.ghi_chu) + '</div>' : '') + '</td></tr>';
    }).join("") + '</tbody></table>' : '<div class="muted" style="margin-top:8px">Đoạn không có lượt thực thể chuẩn nào để chấm.</div>';
  const s5 = gate +
    '<div style="height:14px"></div><div class="verdict"><b style="font-size:13px">Chấm T25:</b><span class="chip ' + ev[1] + '">' + ev[0] + '</span>' +
      (t25.kich_hoat === "co" ? '<span class="chip acc">kích hoạt</span>' : '<span class="chip">không kích hoạt</span>') + '</div>' +
    '<div class="mini">' +
      '<div>CO_QUAN chuẩn<b>' + esc(t25.co_quan_chuan) + '</b></div>' +
      '<div>Sai rõ trước → sau<b>' + esc(t25.sai_ro_truoc) + ' → ' + esc(t25.van_sai) + '</b></div>' +
      '<div>Sửa được<b>' + esc(t25.sua_duoc) + '</b></div>' +
      '<div>Chuẩn hóa biến thể<b>' + esc(t25.chuan_hoa) + '</b></div>' +
      '<div>Lỗi thực thể mới<b>' + esc(t25.loi_thuc_the_moi) + '</b></div>' +
      '<div>VAN_BAN giữ đúng<b>' + esc(t25.van_ban_giu_dung) + '</b></div>' +
      '<div>Lỗi mới ngoài thực thể<b>' + esc(t25.loi_khac_moi_nang) + ' nặng, ' + esc(t25.loi_khac_moi_nhe) + ' nhẹ</b></div>' +
    '</div>' +
    (errs.length ? '<ul class="errs">' + errs.map(x => { const m = x.match(/^\[(nang|nhe)\]\s*(.*)$/); return '<li>' + (m ? '<span class="chip ' + (m[1] === "nang" ? "bad" : "warn") + '">' + (m[1] === "nang" ? "nặng" : "nhẹ") + '</span> ' + esc(m[2]) : esc(x)) + '</li>'; }).join("") + '</ul>' : '') +
    (t25.loi_khac_duoc_sua ? '<div class="quote">Lỗi khác được sửa: ' + esc(t25.loi_khac_duoc_sua) + '</div>' : '') +
    (t25.nhan_xet ? '<div class="quote">Nhận xét T25: ' + esc(t25.nhan_xet) + '</div>' : '') + entTbl;

  $("#hy-detail").innerHTML = '<div class="card"><div class="dh"><span class="faint mono">#' + h.stt + '</span><h3>' + esc(h.id) + '</h3>' +
    '<span class="chip ' + d[1] + '">' + d[0] + '</span><span class="chip ' + ev[1] + '">T25: ' + ev[0] + '</span>' +
    '<button type="button" class="jumpbtn" style="margin-left:auto" data-jump-ner="' + esc(h.id) + '">Xem span NER →</button></div><div class="steps">' +
    step(1, "Câu gốc tiếng Việt", "retranslation_pairs_20.jsonl", s1) +
    step(2, "Span B thô &amp; quyết định lọc", "hint_log.jsonl, span_decisions", s2) +
    step(3, "Prompt HY_TERMS gửi Hy-MT2", "hint_log.jsonl, user_prompt", s3, !h.prompt) +
    step(4, "So sánh bản gốc và bản cuối", "baseline_en, final_en, candidate_en", s4) +
    step(5, "Cổng hậu kiểm &amp; chấm T25", "validation, bang_cham_*.csv", s5) +
    '</div></div>';
}
$("#hy-detail").addEventListener("mouseover", e => {
  const tr = e.target.closest("tr[data-grp]"); if (!tr) return;
  document.querySelectorAll(".hl").forEach(x => x.classList.remove("hl"));
  document.querySelectorAll('mark[data-grp="' + tr.getAttribute("data-grp") + '"]').forEach(x => x.classList.add("hl"));
  tr.classList.add("hov");
});
$("#hy-detail").addEventListener("mouseout", e => {
  const tr = e.target.closest("tr[data-grp]");
  if (!tr || (e.relatedTarget && tr.contains(e.relatedTarget))) return;
  tr.classList.remove("hov");
  document.querySelectorAll(".hl").forEach(x => x.classList.remove("hl"));
});
$("#ner-detail").addEventListener("click", e => {
  const b = e.target.closest("[data-jump-hy]"); if (!b) return;
  hs.sel = b.dataset.jumpHy; showTab("hy"); renderHyList(); renderHy();
  $("#hy-detail").scrollIntoView({behavior:"smooth", block:"start"});
});
$("#hy-detail").addEventListener("click", e => {
  const b = e.target.closest("[data-jump-ner]"); if (!b) return;
  const sid = b.dataset.jumpNer;
  if (!nerFiltered().some(s => s.id === sid)) {
    st.dom = "all"; st.diff = false; st.gold = false; st.ctx = false; st.q = "";
    $("#domseg").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x.dataset.d === "all"));
    ["f-diff","f-gold","f-ctx"].forEach(id => { $("#"+id).checked = false; });
    $("#f-q").value = "";
    renderScores();
  }
  st.sel = sid; showTab("ner"); renderList();
  const cur = $("#ner-list .item[aria-current=true]");
  if (cur) cur.scrollIntoView({block:"nearest"});
  $("#ner-detail").scrollIntoView({behavior:"smooth", block:"start"});
});

/* ================== khởi động ================== */
renderScores();
renderList();
hs.sel = (findHy(EXAMPLES[0].id) || D.hy[0]).id;
renderHyTop();
renderHyList();
renderHy();
if (location.hash === "#hy") showTab("hy");
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    sys.exit(main())
