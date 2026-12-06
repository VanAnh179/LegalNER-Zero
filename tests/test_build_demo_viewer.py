import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_demo_viewer.py"
spec = importlib.util.spec_from_file_location("build_demo_viewer", SCRIPT)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)

# Gói T29 không nằm trong Git; đặt biến này để chạy thêm kiểm thử trên gói thật.
BUNDLE = os.environ.get("LEGALNER_T29_ZIP")


def seg(segment_id, *entities):
    return {"segment_id": segment_id,
            "entities": [{"start": s, "end": e, "label": lab} for s, e, lab in entities]}


class ScoreTest(unittest.TestCase):
    def test_counts_gold_and_micro_like_scores_json(self):
        gold = [seg("d/1", (0, 5, "CO_QUAN"), (10, 20, "VAN_BAN")), seg("d/2", (0, 3, "CO_QUAN"))]
        pred = [seg("d/1", (0, 5, "CO_QUAN"), (10, 19, "VAN_BAN")), seg("d/2")]
        out = viewer.score(gold, pred)
        self.assertEqual({k: out["CO_QUAN"][k] for k in ("tp", "fp", "fn", "gold")},
                         {"tp": 1, "fp": 0, "fn": 1, "gold": 2})
        self.assertEqual({k: out["VAN_BAN"][k] for k in ("tp", "fp", "fn", "gold")},
                         {"tp": 0, "fp": 1, "fn": 1, "gold": 1})
        micro = out["micro"]
        self.assertEqual((micro["tp"], micro["fp"], micro["fn"], micro["gold"]), (1, 1, 2, 3))
        self.assertAlmostEqual(micro["precision"], 0.5)
        self.assertAlmostEqual(micro["recall"], 1 / 3)
        self.assertAlmostEqual(micro["f1"], 0.4)

    def test_missing_prediction_segment_is_an_error(self):
        with self.assertRaises(ValueError):
            viewer.score([seg("d/1"), seg("d/2")], [seg("d/1")])

    def test_same_number(self):
        self.assertTrue(viewer.same_number(0.1 + 0.2, 0.3))
        self.assertTrue(viewer.same_number(None, None))
        self.assertFalse(viewer.same_number(None, 0.0))
        self.assertFalse(viewer.same_number(3, 4))


class ChecksTest(unittest.TestCase):
    def test_failed_lists_only_mismatches(self):
        ck = viewer.Checks()
        self.assertTrue(ck.add("g", "a", 1, 1))
        self.assertFalse(ck.add("g", "b", 1, 2))
        self.assertEqual([c["name"] for c in ck.failed], ["b"])


class RenderTest(unittest.TestCase):
    def test_payload_cannot_close_the_script_block(self):
        data = {"text": "</script><script>alert(1)</script>", "line": "a b c"}
        html = viewer.render_html(data)
        block = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
        self.assertNotIn("</", block)
        self.assertNotIn(" ", block)
        self.assertEqual(json.loads(block), data)

    def test_page_blocks_network_and_has_no_check_panel(self):
        html = viewer.render_html({})
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("default-src 'none'", html)
        for gone in ('id="srcbox"', 'id="ckpill"', 'id="recheck"'):
            self.assertNotIn(gone, html)
        self.assertIn('data-jump-ner="', html)
        self.assertIn('data-jump-hy="', html)
        self.assertIn('$("#hy-detail").addEventListener("mouseout"', html)


@unittest.skipUnless(BUNDLE and Path(BUNDLE).is_file(), "đặt LEGALNER_T29_ZIP để kiểm trên gói T29 thật")
class RealBundleTest(unittest.TestCase):
    def test_locked_bundle_passes_every_check(self):
        data, ck = viewer.build(viewer.Bundle(BUNDLE))
        self.assertEqual(ck.failed, [])
        self.assertEqual(len(data["ner"]), 120)
        self.assertEqual(len(data["hy"]), 20)
        self.assertEqual(data["meta"]["nchecks"], len(ck.items))
        self.assertEqual(data["meta"]["code"], "main@7f17891")
        self.assertEqual(data["meta"]["ab_code"], "main@63dd099")

    def test_output_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            a, b = Path(tmp, "a.html"), Path(tmp, "b.html")
            self.assertEqual(viewer.main([BUNDLE, "-o", str(a)]), 0)
            self.assertEqual(viewer.main([BUNDLE, "-o", str(b)]), 0)
            self.assertEqual(hashlib.sha256(a.read_bytes()).hexdigest(),
                             hashlib.sha256(b.read_bytes()).hexdigest())

    def test_edited_number_stops_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp, "bad.zip")
            with zipfile.ZipFile(BUNDLE) as src, zipfile.ZipFile(bad, "w", zipfile.ZIP_DEFLATED) as dst:
                for info in src.infolist():
                    raw = src.read(info)
                    if info.filename.endswith("04_demo_eval_t25/tong_hop.json"):
                        doc = json.loads(raw)
                        doc["loi_thuc_the_moi"] += 1
                        raw = json.dumps(doc, ensure_ascii=False).encode("utf-8")
                    dst.writestr(info, raw)
            _, ck = viewer.build(viewer.Bundle(str(bad)))
            names = {c["name"] for c in ck.failed}
            self.assertIn("loi_thuc_the_moi", names)
            self.assertIn("SHA-256 của ZIP khớp bản đã khóa ở Mục 7", names)
            out = Path(tmp, "page.html")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(viewer.main([str(bad), "-o", str(out)]), 1)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
