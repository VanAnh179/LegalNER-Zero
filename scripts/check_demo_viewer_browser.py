"""Thử demo_viewer.html trên Edge/Chrome headless: lỗi console, mạng, tương tác, số liệu.

Cách chạy (cần Playwright và Edge/Chrome; không bắt buộc cho việc sinh trang):
    pip install playwright
    python scripts/check_demo_viewer_browser.py outputs/demo_viewer/demo_viewer.html duong_dan/legalner_zero_bundle_20261202.zip outputs/demo_viewer/anh
"""
import collections
import io
import csv
import json
import sys
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf-8")
HTML = Path(sys.argv[1]).resolve()
ZIP = Path(sys.argv[2])
SHOTS = Path(sys.argv[3])
SHOTS.mkdir(parents=True, exist_ok=True)

zf = zipfile.ZipFile(ZIP)
root = "legalner_zero_bundle_20261202/"
scores = json.loads(zf.read(root + "02_ab_public_test_120/eval/scores.json"))["scores"]
th = json.loads(zf.read(root + "04_demo_eval_t25/tong_hop.json"))
samples = [json.loads(l) for l in zf.read(root + "01_annotations_and_guidelines/test_sample_120.jsonl").decode("utf-8").splitlines() if l.strip()]
dom_n = collections.Counter(s["domain"] for s in samples)
dom_n["all"] = len(samples)
cham = list(csv.DictReader(io.StringIO(zf.read(root + "04_demo_eval_t25/bang_cham_20_doan.csv").decode("utf-8-sig"))))


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def run(channel):
    problems = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("console", lambda m: problems.append(f"console.{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.on("request", lambda r: problems.append(f"request: {r.url}") if not r.url.startswith(("file:", "data:")) else None)
        page.on("requestfailed", lambda r: problems.append(f"requestfailed: {r.url}"))
        page.goto(HTML.as_uri())
        page.wait_for_selector("#scores table.rt")
        page.screenshot(path=str(SHOTS / f"{channel}_ner.png"))

        # Khung kiểm tra số liệu đã bỏ khỏi trang.
        assert page.locator("#srcbox, #ckpill, #recheck").count() == 0

        # Bảng điểm khớp scores.json cho cả 3 phạm vi; số đoạn trong danh sách khớp gói.
        checked = 0
        for scope in ("all", "Bat_dong_san", "Thu_tuc_to_tung"):
            page.locator(f'#domseg button[data-d="{scope}"]').click()
            rows = page.locator("#scores table.rt tbody tr")
            for idx, lab in enumerate(("CO_QUAN", "VAN_BAN", "micro")):
                txt = rows.nth(idx).inner_text()
                for mode in ("A", "B"):
                    r = scores[f"{mode}|{scope}"][lab]
                    for field in ("precision", "recall", "f1"):
                        assert f3(r[field]) in txt, (scope, lab, mode, field, txt)
                    assert f"{r['tp']} / {r['fp']} / {r['fn']}" in txt, (scope, lab, mode, txt)
                    checked += 1
            n_items = page.locator("#ner-list .item").count()
            assert n_items == dom_n[scope], (scope, n_items)
        page.locator('#domseg button[data-d="all"]').click()

        # Bộ lọc.
        for fid in ("f-diff", "f-gold", "f-ctx"):
            page.locator(f"#{fid}").check()
            assert page.locator("#ner-list .item").count() > 0, fid
            page.locator(f"#{fid}").uncheck()
        page.locator("#f-q").fill("SEG_000010")
        assert page.locator("#ner-list .item").count() >= 1
        page.locator("#f-q").fill("")

        # Bấm qua cả 120 đoạn, mỗi đoạn phải vẽ đủ 3 làn.
        items = page.locator("#ner-list .item")
        for i in range(items.count()):
            items.nth(i).click()
            assert page.locator("#ner-detail .lane").count() == 3, i
        # Rê chuột lên span đầu tiên để thử tooltip.
        page.locator("#ner-list .item").first.click()
        marks = page.locator("#ner-detail mark.sp")
        if marks.count():
            marks.first.hover()
            assert page.locator("#tip.on").count() == 1

        # Tab 2.
        page.locator("#tab-hy").click()
        page.wait_for_selector("#hysum .strip")
        txt = page.locator("#hysum").inner_text()
        dl, cq = th["doan_co_loi_ro"], th["co_quan_luot"]
        for want in (f"{dl['sua_het']}/{dl['tong']}", f"{cq['ket_qua']['sua_duoc']}/{cq['goc']['sai']}",
                     f"{th['van_ban_luot']['ket_qua']['giu_nguyen']}/{th['van_ban_luot']['tong']}",
                     th["quyet_dinh_dung_tren_doan_kich_hoat"]):
            assert want in txt, (want, txt)
        page.screenshot(path=str(SHOTS / f"{channel}_hy.png"))
        cells = page.locator("#hysum .cell")
        assert cells.count() == th["so_doan"]
        for i in range(cells.count()):
            cells.nth(i).click()
            assert page.locator("#hy-detail .step").count() == 5, i
        ex = page.locator("#examples .ex")
        assert ex.count() == 4
        for i in range(4):
            ex.nth(i).click()
            sid = ex.nth(i).get_attribute("data-id")
            row = next(r for r in cham if r["segment_id"] == sid)
            assert row["nhan_xet"] in ex.nth(i).inner_text(), sid
        hy_items = page.locator("#hy-list .item")
        for i in range(hy_items.count()):
            hy_items.nth(i).click()
        page.keyboard.press("ArrowDown")

        # Giao diện tối.
        page.locator("#theme").click()
        assert page.evaluate("document.documentElement.dataset.theme") == "dark"
        page.screenshot(path=str(SHOTS / f"{channel}_hy_dark.png"))
        page.locator("#tab-ner").click()
        page.screenshot(path=str(SHOTS / f"{channel}_ner_dark.png"))
        browser.close()
    return checked, problems


ok = True
for ch in ("msedge", "chrome"):
    try:
        n, probs = run(ch)
    except Exception as e:  # noqa: BLE001
        print(f"[{ch}] LỖI: {e!r}")
        ok = False
        continue
    print(f"[{ch}] {n} dòng điểm khớp scores.json; {len(probs)} lỗi console/mạng")
    for x in probs:
        print("   ", x)
    ok = ok and not probs
sys.exit(0 if ok else 1)
