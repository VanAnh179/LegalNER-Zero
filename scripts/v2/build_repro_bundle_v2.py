"""T69: Build and verify the LegalNER-Zero v2 reproducibility bundle (legalner_zero_v2_bundle.zip).

Packages all 21 frozen artifacts locked in configs/v2/locked_eval_g3.json, the Gate 3 lock
manifest itself, supporting check logs and the verified T57 human-review CSV, together with
SHA256SUMS.txt and BUNDLE_MANIFEST.json.

Before writing the archive, the script:
  1. Verifies every locked artifact against its SHA-256 in configs/v2/locked_eval_g3.json.
  2. Verifies outputs/v2/t57_human_review/phieu_ra_tay_60.csv reproduces ket_qua_ra_tay.json
     via scripts/v2/t57_human_review.py score (unless --skip-t57-check).
  3. Runs the full unittest suite (v1 + v2) under tests/ (unless --skip-tests).

Usage:
  python scripts/v2/build_repro_bundle_v2.py
  python scripts/v2/build_repro_bundle_v2.py --verify-only outputs/ban_giao_tai_lap/legalner_zero_v2_bundle.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_ROOT = "legalner_zero_v2_bundle"
FIXED_ZIP_TIME = (2026, 12, 20, 0, 0, 0)

DEFAULT_EXTRA_FILES = (
    "configs/v2/locked_eval_g3.json",
    "outputs/v2/t54_g2_official/check_log.txt",
    "outputs/v2/t57_human_review/phieu_ra_tay_60.csv",
    "outputs/v2/t65_gd3_official/check_log.txt",
    "outputs/v2/t65_gd3_official/m1_case_aug_check_log.txt",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo_root: Path) -> dict:
    info: dict[str, object] = {"commit": None, "branch": None, "clean": None}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["clean"] = status == ""
    except Exception:
        pass
    return info


def verify_locked_files(repo_root: Path, lock_data: dict) -> dict[str, str]:
    locked = lock_data.get("frozen_artifacts_sha256", {})
    if not locked:
        raise ValueError("locked_eval_g3.json has empty frozen_artifacts_sha256")
    verified: dict[str, str] = {}
    errors: list[str] = []
    for rel_path, expected in locked.items():
        path = repo_root / rel_path
        if not path.is_file():
            errors.append(f"missing locked file: {rel_path}")
            continue
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"SHA-256 mismatch for {rel_path}: got {actual}, expected {expected}")
            continue
        verified[rel_path] = actual
    if errors:
        raise RuntimeError("Locked artifact verification failed:\n  " + "\n  ".join(errors))
    return verified


def verify_t57_csv(repo_root: Path) -> dict:
    csv_path = repo_root / "outputs/v2/t57_human_review/phieu_ra_tay_60.csv"
    ref_path = repo_root / "outputs/v2/t57_human_review/ket_qua_ra_tay.json"
    script_path = repo_root / "scripts/v2/t57_human_review.py"
    if not csv_path.is_file() or not ref_path.is_file():
        raise FileNotFoundError(f"Missing T57 review files: {csv_path} or {ref_path}")
    proc = subprocess.run(
        [sys.executable, str(script_path), "score", "--sheet", str(csv_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"t57_human_review.py score failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
    got = json.loads(proc.stdout)
    want = json.loads(ref_path.read_text(encoding="utf-8"))
    if got.get("unfilled_or_invalid"):
        raise RuntimeError(f"T57 CSV has invalid/unfilled verdicts: {got['unfilled_or_invalid']}")
    if got.get("rows") != want.get("rows") or got.get("groups") != want.get("groups"):
        raise RuntimeError("T57 CSV score output does not match ket_qua_ra_tay.json")
    return {"verified": True, "rows": got["rows"], "strict_correct": got["groups"]["tat_ca"]["strict_correct"]}


def run_all_unittests(repo_root: Path) -> dict:
    env = dict(os.environ)
    src_dir = str(repo_root / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    v1_zip = repo_root / "outputs/ban_giao_tai_lap/legalner_zero_bundle_20261202.zip"
    if "LEGALNER_T29_ZIP" not in env and v1_zip.is_file():
        env["LEGALNER_T29_ZIP"] = str(v1_zip)
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    ran_m = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", combined)
    skip_m = re.search(r"skipped=(\d+)", combined)
    summary = {
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "tests_ran": int(ran_m.group(1)) if ran_m else None,
        "seconds": float(ran_m.group(2)) if ran_m else None,
        "skipped": int(skip_m.group(1)) if skip_m else 0,
    }
    if proc.returncode != 0:
        raise RuntimeError(f"Unittest suite failed (rc={proc.returncode}):\n{combined[-3000:]}")
    return summary


def _write_zip_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data)


def build_bundle(
    repo_root: Path,
    lock_path: Path,
    out_zip: Path,
    *,
    extra_files: tuple[str, ...] = DEFAULT_EXTRA_FILES,
    skip_tests: bool = False,
    skip_t57_check: bool = False,
) -> dict:
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    locked_hashes = verify_locked_files(repo_root, lock_data)

    t57_status = {"verified": False, "skipped": True}
    if not skip_t57_check:
        t57_status = verify_t57_csv(repo_root)

    test_summary = {"passed": None, "skipped_run": True}
    if not skip_tests:
        test_summary = run_all_unittests(repo_root)

    # Collect unique files to package (locked 21 + existing extra audit files)
    packaged: dict[str, bytes] = {}
    file_hashes: dict[str, str] = {}
    extra_included: list[str] = []

    for rel_path in sorted(locked_hashes):
        data = (repo_root / rel_path).read_bytes()
        packaged[rel_path] = data
        file_hashes[rel_path] = locked_hashes[rel_path]

    for rel_path in extra_files:
        if rel_path in packaged:
            continue
        path = repo_root / rel_path
        if path.is_file():
            data = path.read_bytes()
            packaged[rel_path] = data
            file_hashes[rel_path] = sha256_bytes(data)
            extra_included.append(rel_path)

    sha_lines = [f"{file_hashes[rel]}  {rel}" for rel in sorted(file_hashes)]
    sha_bytes = ("\n".join(sha_lines) + "\n").encode("utf-8")

    manifest = {
        "bundle_name": out_zip.name,
        "lock_version": lock_data.get("version"),
        "locked_on": lock_data.get("locked_on"),
        "decision": lock_data.get("decision"),
        "git": git_info(repo_root),
        "locked_files_count": len(locked_hashes),
        "extra_files_count": len(extra_included),
        "total_data_files": len(file_hashes),
        "extra_files": sorted(extra_included),
        "t57_human_review_csv": t57_status,
        "unittest": test_summary,
        "sha256sums_sha256": sha256_bytes(sha_bytes),
        "files_sha256": dict(sorted(file_hashes.items())),
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path in sorted(packaged):
            _write_zip_bytes(zf, f"{BUNDLE_ROOT}/{rel_path}", packaged[rel_path])
        _write_zip_bytes(zf, f"{BUNDLE_ROOT}/SHA256SUMS.txt", sha_bytes)
        _write_zip_bytes(zf, f"{BUNDLE_ROOT}/BUNDLE_MANIFEST.json", manifest_bytes)

    return manifest


def verify_bundle(zip_path: Path, lock_path: Path | None = None) -> dict:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Bundle not found: {zip_path}")
    errors: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        sums_name = f"{BUNDLE_ROOT}/SHA256SUMS.txt"
        manifest_name = f"{BUNDLE_ROOT}/BUNDLE_MANIFEST.json"
        if sums_name not in names:
            raise RuntimeError(f"Missing {sums_name} in bundle")
        if manifest_name not in names:
            raise RuntimeError(f"Missing {manifest_name} in bundle")

        sums_text = zf.read(sums_name).decode("utf-8")
        checked = 0
        archived_hashes: dict[str, str] = {}
        for line in sums_text.splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            rel = rel.strip().lstrip("*")
            arc = f"{BUNDLE_ROOT}/{rel}"
            if arc not in names:
                errors.append(f"missing archived entry: {rel}")
                continue
            actual = sha256_bytes(zf.read(arc))
            if actual != digest:
                errors.append(f"SHA-256 mismatch in zip for {rel}: got {actual}, expected {digest}")
            archived_hashes[rel] = actual
            checked += 1

        # Cross-check against locked_eval_g3.json (external or inside bundle)
        lock_data = None
        if lock_path and lock_path.is_file():
            lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        elif f"{BUNDLE_ROOT}/configs/v2/locked_eval_g3.json" in names:
            lock_data = json.loads(zf.read(f"{BUNDLE_ROOT}/configs/v2/locked_eval_g3.json").decode("utf-8"))

        locked_checked = 0
        if lock_data is not None:
            for rel, expected in lock_data.get("frozen_artifacts_sha256", {}).items():
                got = archived_hashes.get(rel)
                if got is None:
                    errors.append(f"locked artifact missing from bundle: {rel}")
                elif got != expected:
                    errors.append(f"locked artifact hash mismatch for {rel}")
                else:
                    locked_checked += 1

    if errors:
        raise RuntimeError("Bundle verification failed:\n  " + "\n  ".join(errors))
    return {"zip": str(zip_path), "checked_entries": checked, "locked_verified": locked_checked, "ok": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--lock", type=Path, default=ROOT / "configs/v2/locked_eval_g3.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ban_giao_tai_lap/legalner_zero_v2_bundle.zip")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running the unittest suite before bundling")
    parser.add_argument("--skip-t57-check", action="store_true", help="Skip re-scoring outputs/v2/t57_human_review/phieu_ra_tay_60.csv")
    parser.add_argument("--verify-only", type=Path, help="Verify an existing v2 bundle ZIP instead of building")
    args = parser.parse_args(argv)

    if args.verify_only:
        res = verify_bundle(args.verify_only, args.lock if args.lock.is_file() else None)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    manifest = build_bundle(
        args.repo_root,
        args.lock,
        args.out,
        skip_tests=args.skip_tests,
        skip_t57_check=args.skip_t57_check,
    )
    ver = verify_bundle(args.out, args.lock)
    print(
        f"Built & verified {args.out} ({args.out.stat().st_size:,} bytes): "
        f"{ver['locked_verified']} locked + {manifest['extra_files_count']} extra files, "
        f"t57_csv={manifest['t57_human_review_csv'].get('verified')}, "
        f"unittest={manifest['unittest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
