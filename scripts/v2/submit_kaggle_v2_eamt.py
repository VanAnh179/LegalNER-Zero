"""Submit Stage 3 v2 EA-MT experiments (MT-1..MT-4) on frozen HY-MT2-1.8B A1 to private Kaggle T4.

Mounts `abcdefgh234/vlsp26-hy-a1-merged` (verified against EXPECTED_A1_SHA256), embeds
the deterministic EA-MT v2 code and zlib-compressed locked inputs, and executes one or
more suites (e.g. T63: `test120` [MT-1..MT-4] + `bat_dong_san_5docs` [MT-0, MT-2..MT-4]).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import zlib

from legalner_zero.v2.locked_eval import read_jsonl

EXPECTED_A1_SHA256 = "5dc305ae6c33c15a8440a4a8f9183e411004079eb737bc2da417b6a932dead81"


def _pack_blob(data: dict) -> str:
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def build_t63_suites_payload(
    *,
    test120_baseline: Path,
    vlsp_ner_1403: Path,
    glossary_v1: Path,
    glossary_v2: Path,
    doc_entity_table: Path,
    vlsp_baseline_1403: Path | None = None,
    include_test120: bool = True,
    domains: list[str] | None = None,
    domain_suite_name: str = "bat_dong_san_5docs",
    domain_configs: list[str] | None = None,
    allow_generate_domain_baseline: bool = False,
    pap_ner: Path | None = None,
    pap_doc_entity_table: Path | None = None,
    pap_suite_name: str = "pap_ner_mt_200",
    pap_configs: list[str] | None = None,
) -> dict:
    """Build compact JSON-serializable suites payload for T63 (and reusable for T64/T65).

    For VLSP domain suites (e.g. `bat_dong_san_5docs`, `thu_tuc_to_tung_4docs`), requires the
    official locked A1 MT-0 baseline (`vlsp_baseline_1403`) extracted from VLSP `generation_trace.jsonl`
    and verifies 100% exact match against `test120_baseline` on all overlapping segments.
    """
    v2_ner_rows = read_jsonl(vlsp_ner_1403)
    v2_ner_by_id = {str(r["segment_id"]): r for r in v2_ner_rows}
    t120_rows = read_jsonl(test120_baseline)
    t120_by_id = {str(r["segment_id"]): r for r in t120_rows}

    suites: list[dict] = []
    if include_test120:
        t120_ner = [v2_ner_by_id[str(r["segment_id"])] for r in t120_rows if str(r["segment_id"]) in v2_ner_by_id]
        if len(t120_ner) != len(t120_rows):
            raise ValueError(f"M1-full NER coverage mismatch on test120: {len(t120_ner)}/{len(t120_rows)}")
        suites.append(
            {
                "name": "test120",
                "configs": ["MT-1", "MT-2", "MT-3", "MT-4"],
                "generate_missing_baseline": False,
                "segments": t120_rows,
                "v2_ner": t120_ner,
            }
        )

    if domains:
        dom_set = set(domains)
        dom_rows = [r for r in v2_ner_rows if str(r.get("domain") or "") in dom_set]
        if not dom_rows:
            raise ValueError(f"No segments found in {vlsp_ner_1403} for domains {domains}")

        base_1403_by_id: dict[str, dict] = {}
        if vlsp_baseline_1403 is not None and vlsp_baseline_1403.exists():
            base_1403_by_id = {str(r["segment_id"]): r for r in read_jsonl(vlsp_baseline_1403)}
        elif not allow_generate_domain_baseline:
            raise FileNotFoundError(
                f"Official locked A1 MT-0 baseline missing: {vlsp_baseline_1403}. "
                "Extract from VLSP generation_trace.jsonl first (or pass --allow-generate-domain-baseline for non-VLSP suites)."
            )

        dom_segments: list[dict] = []
        missing_base = 0
        for r in dom_rows:
            sid = str(r["segment_id"])
            seg = {
                "segment_id": sid,
                "sample_id": r.get("sample_id") or sid.split(":", 1)[0],
                "doc_id": r.get("sample_id") or sid.split(":", 1)[0],
                "domain": r.get("domain", ""),
                "section_id": r.get("section_id", ""),
                "heading": r.get("heading", ""),
                "text": r["text"],
            }
            if base_1403_by_id:
                if sid not in base_1403_by_id or not str(base_1403_by_id[sid].get("hy_mt2_en") or "").strip():
                    missing_base += 1
                else:
                    hy_en = str(base_1403_by_id[sid]["hy_mt2_en"])
                    if sid in t120_by_id and str(t120_by_id[sid]["hy_mt2_en"]) != hy_en:
                        raise ValueError(f"Locked A1 MT-0 mismatch vs test120 on {sid}")
                    seg["hy_mt2_en"] = hy_en
                    seg["source_run_id"] = base_1403_by_id[sid].get("source_run_id", "")
            dom_segments.append(seg)

        if base_1403_by_id and missing_base > 0:
            raise ValueError(f"{missing_base} segment(s) in {domains} missing from {vlsp_baseline_1403}")

        suites.append(
            {
                "name": domain_suite_name,
                "configs": list(domain_configs or ["MT-2", "MT-3", "MT-4"]),
                "generate_missing_baseline": not bool(base_1403_by_id),
                "segments": dom_segments,
                "v2_ner": dom_rows,
            }
        )

    doc_table_text = doc_entity_table.read_text(encoding="utf-8-sig")
    if pap_ner is not None:
        pap_suite, pap_table_text = build_pap_suite(
            pap_ner=pap_ner,
            pap_doc_entity_table=pap_doc_entity_table,
            suite_name=pap_suite_name,
            configs=list(pap_configs or ["MT-2", "MT-3", "MT-4"]),
            vlsp_doc_ids={json.loads(line)["doc_id"] for line in doc_table_text.splitlines() if line.strip()},
        )
        suites.append(pap_suite)
        doc_table_text = doc_table_text.rstrip("\n") + "\n" + pap_table_text.lstrip("\n")

    return {
        "glossary_v1_jsonl": glossary_v1.read_text(encoding="utf-8-sig"),
        "glossary_v2_jsonl": glossary_v2.read_text(encoding="utf-8-sig"),
        "doc_entity_table_jsonl": doc_table_text,
        "suites": suites,
    }


def build_pap_suite(
    *,
    pap_ner: Path,
    pap_doc_entity_table: Path | None,
    suite_name: str,
    configs: list[str],
    vlsp_doc_ids: set[str],
) -> tuple[dict, str]:
    """Build the pap_ner_mt_200 suite (T64): one document per administrative procedure.

    PAP_NER has no locked HY-MT2 trace, so MT-0 is generated on the Kaggle GPU with the
    same frozen A1 weights and the VLSP A1 plain prompt (`generate_missing_baseline`).
    The PAP Document Entity Table (T61) is appended to the VLSP table; doc ids must not clash.
    """
    rows = read_jsonl(pap_ner)
    if not rows:
        raise ValueError(f"No rows in {pap_ner}")
    segments: list[dict] = []
    for r in rows:
        sid = str(r["segment_id"])
        if ":" not in sid:
            raise ValueError(f"PAP segment_id without procedure prefix: {sid}")
        doc_id = sid.split(":", 1)[0]
        segments.append(
            {
                "segment_id": sid,
                "sample_id": doc_id,
                "doc_id": doc_id,
                "domain": "PAP_NER",
                "section_id": "",
                "heading": "",
                "text": r["text"],
            }
        )
    if len({s["segment_id"] for s in segments}) != len(segments):
        raise ValueError(f"Duplicate segment_id in {pap_ner}")
    table_text = ""
    if pap_doc_entity_table is not None:
        table_text = pap_doc_entity_table.read_text(encoding="utf-8-sig")
        pap_doc_ids = {json.loads(line)["doc_id"] for line in table_text.splitlines() if line.strip()}
        clash = pap_doc_ids & vlsp_doc_ids
        if clash:
            raise ValueError(f"PAP and VLSP doc entity tables share doc ids: {sorted(clash)[:5]}")
    suite = {
        "name": suite_name,
        "configs": configs,
        "generate_missing_baseline": True,
        "segments": segments,
        "v2_ner": [{"segment_id": str(r["segment_id"]), "entities": r.get("entities") or []} for r in rows],
    }
    return suite, table_text


def render_kaggle_eamt_script(
    *,
    sources: dict[str, str],
    payload_b64: str,
    code_ref: str,
    expected_weights_sha256: str,
    repetition_penalty: float,
    mbr_samples: int,
    baseline_batch_size: int,
) -> str:
    return f'''"""Private Kaggle T4 runner for Stage 3 LegalNER-Zero v2 EA-MT (MT-1..MT-4)."""
import base64
import datetime
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib

WORK = Path("/kaggle/working")
OUT_ROOT = WORK / "v2_eamt"
START = time.monotonic()
CODE_REF = {code_ref!r}
EXPECTED_SHA = {expected_weights_sha256!r}
STATUS = {{
    "state": "initializing",
    "task": "v2_eamt_mt1_mt4",
    "code_ref": CODE_REF,
    "utc_started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "expected_weights_sha256": EXPECTED_SHA,
    "suites": {{}},
}}


def log(msg: str) -> None:
    print(f"[{{time.monotonic() - START:.1f}}s] {{msg}}", flush=True)


def save_status() -> None:
    path = WORK / "kaggle_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_one(pattern: str) -> Path:
    hits = sorted(glob.glob(pattern, recursive=True))
    assert len(hits) == 1, f"Expected 1 match for {{pattern}}, got {{len(hits)}}: {{hits}}"
    return Path(hits[0])


def main() -> None:
    save_status()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")

    # HY-MT2 tokenizer.json requires transformers>=5.6 and tokenizers>=0.21
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    need_install = False
    try:
        import transformers as _tf
        import tokenizers as _tk
        from packaging.version import Version
        if Version(_tf.__version__) < Version("5.6") or Version(_tk.__version__) < Version("0.21"):
            need_install = True
        else:
            log(f"Using preinstalled transformers=={{_tf.__version__}}, tokenizers=={{_tk.__version__}}")
    except Exception:
        need_install = True

    if need_install:
        log("Installing transformers>=5.8.1,<6 tokenizers>=0.22.2 accelerate safetensors")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
             "transformers>=5.8.1,<6", "tokenizers>=0.22.2", "accelerate", "safetensors"],
            check=True,
            timeout=300,
        )

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    import torch
    import transformers

    assert torch.cuda.is_available(), "CUDA GPU required for HY-MT2-1.8B A1 FP16 inference"
    _init = torch.empty(1, device="cuda:0")
    del _init
    torch.cuda.synchronize()

    weights_path = find_one("/kaggle/input/**/model.safetensors")
    model_dir = weights_path.parent
    actual_sha = sha256_file(weights_path)
    if EXPECTED_SHA:
        assert actual_sha == EXPECTED_SHA, f"Wrong weights SHA-256: {{actual_sha}}"

    STATUS["environment"] = {{
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "transformers": transformers.__version__,
        "model_dir": str(model_dir),
        "weights_sha256": actual_sha,
    }}
    log("Runtime ready: " + json.dumps(STATUS["environment"]))
    save_status()

    # Unpack embedded code & inputs into /tmp so /kaggle/working stays clean
    stage = Path("/tmp/stage_eamt")
    for rel, src in {sources!r}.items():
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(src, encoding="utf-8")

    payload = json.loads(zlib.decompress(base64.b64decode({payload_b64!r})).decode("utf-8"))
    inp = stage / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    gl_v1_path = inp / "t22_co_quan_glossary.jsonl"
    gl_v2_path = inp / "dynamic_glossary_clean.jsonl"
    doc_tbl_path = inp / "doc_entity_table.jsonl"
    gl_v1_path.write_text(payload["glossary_v1_jsonl"], encoding="utf-8")
    gl_v2_path.write_text(payload["glossary_v2_jsonl"], encoding="utf-8")
    doc_tbl_path.write_text(payload["doc_entity_table_jsonl"], encoding="utf-8")

    sys.path.insert(0, str(stage))
    spec = importlib.util.spec_from_file_location("run_eamt_v2", stage / "run_eamt_v2.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    from legalner_zero.hymt2_demo import build_glossary_index, load_glossary
    from legalner_zero.v2.eamt_pipeline import DocumentEntityMemory, load_v2_glossary

    glossary_v1 = build_glossary_index(load_glossary(gl_v1_path))
    glossary_v2 = load_v2_glossary(gl_v2_path)
    doc_memory = DocumentEntityMemory.from_jsonl(doc_tbl_path)

    translator = runner.HFHyMT2EAMTTranslator(
        model_dir,
        device="cuda:0",
        dtype_name="float16",
        repetition_penalty={repetition_penalty!r},
        expected_weights_sha256=EXPECTED_SHA,
    )
    translator.load()
    log("Loaded frozen HY-MT2-1.8B A1 successfully")

    for suite in payload["suites"]:
        sname = suite["name"]
        STATUS["state"] = f"running_{{sname}}"
        save_status()
        log(f"Starting suite {{sname}} (rows={{len(suite['segments'])}}, configs={{suite['configs']}})")
        v2_ner_by_id = {{str(r["segment_id"]): (r.get("entities") or []) for r in suite["v2_ner"]}}
        summary = runner.run_eamt_suite(
            segments=suite["segments"],
            configs=suite["configs"],
            v2_ner_by_id=v2_ner_by_id,
            v1_ner_by_id=None,
            glossary_v1=glossary_v1,
            glossary_v2=glossary_v2,
            doc_memory=doc_memory,
            translator=translator,
            out_dir=OUT_ROOT / sname,
            dry_run=False,
            generate_missing_baseline=bool(suite["generate_missing_baseline"]),
            baseline_batch_size={baseline_batch_size!r},
            mbr_samples={mbr_samples!r},
        )
        STATUS["suites"][sname] = summary
        save_status()
        log(f"Finished suite {{sname}} in {{summary['total_suite_seconds']}}s")

    STATUS["state"] = "completed"
    STATUS["utc_finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
    STATUS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
    save_status()
    log(f"All suites completed in {{STATUS['total_wall_seconds']}}s (peak VRAM {{STATUS['peak_vram_gb']}} GB)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        STATUS["state"] = "failed"
        STATUS["error"] = repr(exc)
        STATUS["total_wall_seconds"] = round(time.monotonic() - START, 3)
        save_status()
        raise
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, help="Kaggle username/kernel-slug")
    parser.add_argument("--model-dataset", default="abcdefgh234/vlsp26-hy-a1-merged")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--kaggle-bin", default="kaggle")
    parser.add_argument(
        "--test120-baseline",
        type=Path,
        default=Path("outputs/public_test_120_hymt2_baseline/public_test_120_hymt2_baseline.jsonl"),
    )
    parser.add_argument(
        "--vlsp-baseline-1403",
        type=Path,
        default=Path("outputs/v2/vlsp_public_test_1403_hymt2_baseline/vlsp_public_test_1403_hymt2_baseline.jsonl"),
        help="Official locked HY-MT2 A1 MT-0 baseline JSONL extracted for all 1,403 VLSP public test segments",
    )
    parser.add_argument(
        "--allow-generate-domain-baseline",
        action="store_true",
        help="Allow generating MT-0 on-the-fly for non-VLSP domain suites without a locked trace",
    )
    parser.add_argument(
        "--vlsp-ner-1403",
        type=Path,
        default=Path("outputs/v2/t61_vlsp_doc_entity_table/M1-full__vlsp_public_test_1403.jsonl"),
    )
    parser.add_argument(
        "--glossary-v1",
        type=Path,
        default=Path("data/annotations/t22_demo_hymt2/t22_co_quan_glossary.jsonl"),
    )
    parser.add_argument(
        "--glossary-v2",
        type=Path,
        default=Path("outputs/v2/t50_glossary_eamt/dynamic_glossary_clean.jsonl"),
    )
    parser.add_argument(
        "--doc-entity-table",
        type=Path,
        default=Path("outputs/v2/t61_vlsp_doc_entity_table/vlsp_9docs_doc_entity_table.jsonl"),
    )
    parser.add_argument(
        "--pap-ner",
        type=Path,
        default=None,
        help="T64: NER predictions on pap_ner_mt_200 (T61 handover). Adds a PAP suite whose MT-0 is generated on GPU",
    )
    parser.add_argument("--pap-doc-entity-table", type=Path, default=None, help="T61 PAP Document Entity Table")
    parser.add_argument("--pap-suite-name", default="pap_ner_mt_200")
    parser.add_argument("--pap-configs", nargs="+", default=["MT-2", "MT-3", "MT-4"])
    parser.add_argument("--no-test120", action="store_true")
    parser.add_argument("--domains", nargs="*", default=["Bat_dong_san"])
    parser.add_argument("--domain-suite-name", default="bat_dong_san_5docs")
    parser.add_argument("--domain-configs", nargs="+", default=["MT-2", "MT-3", "MT-4"])
    parser.add_argument("--expected-weights-sha256", default=EXPECTED_A1_SHA256)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--mbr-samples", type=int, default=8)
    parser.add_argument("--baseline-batch-size", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-z0-9-]+", args.kernel):
        parser.error("--kernel must be username/kernel-slug")

    root = Path(__file__).resolve().parents[2]
    code_ref = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()

    sources = {
        "legalner_zero/__init__.py": "",
        "legalner_zero/hymt2_demo.py": (root / "src/legalner_zero/hymt2_demo.py").read_text(encoding="utf-8"),
        "legalner_zero/v2/__init__.py": "",
        "legalner_zero/v2/locked_eval.py": (root / "src/legalner_zero/v2/locked_eval.py").read_text(encoding="utf-8"),
        "legalner_zero/v2/eamt_pipeline.py": (root / "src/legalner_zero/v2/eamt_pipeline.py").read_text(encoding="utf-8"),
        "run_eamt_v2.py": (root / "scripts/v2/run_eamt_v2.py").read_text(encoding="utf-8"),
    }

    payload = build_t63_suites_payload(
        test120_baseline=args.test120_baseline,
        vlsp_baseline_1403=args.vlsp_baseline_1403,
        vlsp_ner_1403=args.vlsp_ner_1403,
        glossary_v1=args.glossary_v1,
        glossary_v2=args.glossary_v2,
        doc_entity_table=args.doc_entity_table,
        include_test120=not args.no_test120,
        domains=list(args.domains) if args.domains else None,
        domain_suite_name=args.domain_suite_name,
        domain_configs=list(args.domain_configs),
        allow_generate_domain_baseline=args.allow_generate_domain_baseline,
        pap_ner=args.pap_ner,
        pap_doc_entity_table=args.pap_doc_entity_table,
        pap_suite_name=args.pap_suite_name,
        pap_configs=list(args.pap_configs),
    )
    payload_b64 = _pack_blob(payload)

    script_code = render_kaggle_eamt_script(
        sources=sources,
        payload_b64=payload_b64,
        code_ref=code_ref,
        expected_weights_sha256=args.expected_weights_sha256,
        repetition_penalty=args.repetition_penalty,
        mbr_samples=args.mbr_samples,
        baseline_batch_size=args.baseline_batch_size,
    )
    compile(script_code, "<kaggle_v2_eamt>", "exec")

    metadata = {
        "id": args.kernel,
        "title": args.kernel.split("/", 1)[1].replace("-", " "),
        "code_file": "run_kaggle_v2_eamt.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.model_dataset],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }

    with TemporaryDirectory(prefix="kaggle-v2-eamt-") as directory:
        folder = Path(directory)
        (folder / metadata["code_file"]).write_text(script_code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if args.dry_run:
            suite_desc = [(s["name"], len(s["segments"]), s["configs"]) for s in payload["suites"]]
            print(
                f"Dry-run OK: packaged {len(script_code)} chars for {args.kernel} "
                f"(ref={code_ref}, suites={suite_desc})"
            )
            return 0
        subprocess.run(
            [args.kaggle_bin, "kernels", "push", "-p", str(folder), "--accelerator", args.accelerator],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
