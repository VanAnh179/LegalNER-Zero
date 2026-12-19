import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("build_repro_bundle_v2", ROOT / "scripts/v2/build_repro_bundle_v2.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class BuildReproBundleV2Test(unittest.TestCase):
    def _make_repo(self, base: Path) -> tuple[Path, Path]:
        a = base / "configs/v2/locked_eval_g2.json"
        b = base / "outputs/v2/t54_g2_official/g2_official_scores.json"
        extra = base / "outputs/v2/t54_g2_official/check_log.txt"
        for p, text in ((a, '{"v": 2}\n'), (b, '{"ok": true}\n'), (extra, "errors: 0\n")):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        lock = base / "configs/v2/locked_eval_g3.json"
        lock_data = {
            "version": "g3-v1",
            "locked_on": "2026-12-20",
            "decision": "PASS_AND_FREEZE_STAGE4_OPEN",
            "frozen_artifacts_sha256": {
                "configs/v2/locked_eval_g2.json": hashlib.sha256(a.read_bytes()).hexdigest(),
                "outputs/v2/t54_g2_official/g2_official_scores.json": hashlib.sha256(b.read_bytes()).hexdigest(),
            },
        }
        lock.write_text(json.dumps(lock_data, indent=2), encoding="utf-8")
        return base, lock

    def test_build_and_verify_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, lock = self._make_repo(Path(tmp))
            out_zip = repo / "outputs/ban_giao_tai_lap/legalner_zero_v2_bundle.zip"
            manifest = MOD.build_bundle(
                repo,
                lock,
                out_zip,
                extra_files=("configs/v2/locked_eval_g3.json", "outputs/v2/t54_g2_official/check_log.txt"),
                skip_tests=True,
                skip_t57_check=True,
            )
            self.assertEqual(manifest["locked_files_count"], 2)
            self.assertEqual(manifest["extra_files_count"], 2)
            ver = MOD.verify_bundle(out_zip, lock)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["checked_entries"], 4)
            self.assertEqual(ver["locked_verified"], 2)

    def test_detects_locked_file_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, lock = self._make_repo(Path(tmp))
            (repo / "outputs/v2/t54_g2_official/g2_official_scores.json").write_text('{"ok": false}\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                MOD.build_bundle(repo, lock, repo / "out.zip", skip_tests=True, skip_t57_check=True)

    def test_verify_detects_tampered_zip_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, lock = self._make_repo(Path(tmp))
            out_zip = repo / "bundle.zip"
            MOD.build_bundle(
                repo,
                lock,
                out_zip,
                extra_files=("configs/v2/locked_eval_g3.json",),
                skip_tests=True,
                skip_t57_check=True,
            )
            tampered = repo / "tampered.zip"
            with zipfile.ZipFile(out_zip, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
                for info in zin.infolist():
                    data = zin.read(info.filename)
                    if info.filename.endswith("g2_official_scores.json"):
                        data = b'{"ok": "tampered"}\n'
                    zout.writestr(info, data)
            with self.assertRaises(RuntimeError):
                MOD.verify_bundle(tampered, lock)


if __name__ == "__main__":
    unittest.main()
