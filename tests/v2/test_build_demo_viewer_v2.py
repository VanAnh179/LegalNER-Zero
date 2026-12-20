import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("build_demo_viewer_v2", ROOT / "scripts/v2/build_demo_viewer_v2.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class BuildDemoViewerV2Test(unittest.TestCase):
    def test_render_html_is_offline_and_escapes_script_close(self):
        payload = {
            "meta": {"lock_version": "g3-v1", "locked_on": "2026-12-20", "decision": "PASS", "checks_passed": 1, "checks_total": 1},
            "ner_tiers": {"tier_a_test120": {"title": "Test", "rows": []}},
            "latency": [],
            "diagnostics": {"case_aug": [], "lowercase_drop": 0.1, "m3_surgical_gt12": {}, "f2x2": [], "pap_audit_summary": {}, "pap_audit_samples": []},
            "mt_suites": {"vlsp_test120": {"segments": 120, "reference_units": 23, "rows": []}, "vlsp_9docs": {"segments": 1403, "reference_units": 155, "rows": []}, "pap_ner_mt_200": {"segments": 200, "reference_units": 0, "rows": []}},
            "mt_safety": [],
            "mt_examples": [{"id": "x", "suite": "s", "badge": "b", "note": "</script>", "src": "a", "mt0": "b", "mt2": "c", "mt3": "d", "mt4": "e"}],
            "t57": {"strict_correct": 57, "total": 60, "strict_pct": 95.0, "en_refs": "345/493", "clean_units": "155/255", "comet_ctrl_ref": 0.88, "comet_real10_mean": 0.78, "comet_ctrl_wrong": 0.48},
            "sha256_locked": [],
        }
        html = MOD.render_html(payload)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertIn("<\\/script>", html)

    def test_verifier_catches_missing_lock_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lock.json"
            p.write_text('{"version": "g3-v1", "frozen_artifacts_sha256": {"missing.json": "abc"}}', encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                MOD.collect_and_verify(Path(tmp), p)


if __name__ == "__main__":
    unittest.main()
