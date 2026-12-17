"""Gate 2 locked evaluation: lock-file checks, label-free eval inputs and the run plan of each model family.

The lock file (configs/v2/locked_eval_g2.json) fixes, before any Gate 2 inference, the systems, their checkpoints,
thresholds and context modes, and the SHA-256 of every eval input. Eval inputs carry no gold entities, so inference
cannot read the labels it will be scored on.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PURITY_KEYS = ("n_train_human", "k_prompt_shots", "n_val_human")
INPUT_FIELDS = ("segment_id", "split", "sample_id", "domain", "corpus", "section_id", "kind", "heading", "text")
TIERS = ("tier_a", "tier_b", "tier_c")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_locked_config(path: Path) -> dict:
    """Read the lock file and refuse it unless the zero-shot boundary and every run reference are consistent."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    purity = config.get("zero_shot_purity", {})
    if any(purity.get(key) != 0 for key in PURITY_KEYS):
        raise ValueError(f"zero_shot_purity must set {PURITY_KEYS} to 0, got {purity}")
    systems = config["systems"]
    for name, system in systems.items():
        if system.get("zero_shot_purity", purity) != purity:
            raise ValueError(f"{name}: zero_shot_purity differs from the lock")
        if system["family"] == "gliner":
            thresholds = system["thresholds"]
            if set(thresholds) != {"CO_QUAN", "VAN_BAN"} or not all(0.0 < t < 1.0 for t in thresholds.values()):
                raise ValueError(f"{name}: thresholds must give CO_QUAN and VAN_BAN in (0, 1)")
    inputs = config["eval_inputs"]
    for family, plan in config["runs"].items():
        for name in plan["systems"]:
            if systems[name]["family"] != family:
                raise ValueError(f"{name} is not a {family} system")
        for tier in plan["tiers"]:
            if tier not in inputs:
                raise ValueError(f"run plan names unknown tier {tier}")
    ablation = config.get("context_ablation")
    if ablation:
        if systems[ablation["system"]]["context_mode"] in ablation["modes"]:
            raise ValueError("context_ablation.modes must not repeat the system's main context mode")
    return config


def _neighbor_text(value) -> str:
    if not value:
        return ""
    return value["text"] if isinstance(value, dict) else str(value)


def build_tier_a_rows(segments: list[dict], audits: list[dict]) -> list[dict]:
    """Label-free Tier A rows: the segment's own heading plus the before/after sentences of the v1 A/B context audit.

    The audit gives the nearest complete sentence of the previous/next segment in the same section (ner_context.
    edge_sentence), the same rule build_silver_dev_context.py applied to silver_dev for the T48 ablation.
    """
    by_id = {row["segment_id"]: row for row in audits}
    rows = []
    for seg in segments:
        audit = by_id.get(seg["segment_id"])
        if audit is None:
            raise ValueError(f"{seg['segment_id']} has no context audit row")
        if audit["section_id"] != seg["section_id"]:
            raise ValueError(f"{seg['segment_id']}: audit section {audit['section_id']} != {seg['section_id']}")
        row = {key: seg[key] for key in INPUT_FIELDS if key in seg}
        row["before"] = _neighbor_text(audit.get("before"))
        row["after"] = _neighbor_text(audit.get("after"))
        rows.append(row)
    return rows


def strip_gold(rows: list[dict]) -> list[dict]:
    """Keep the identifying and text fields only, so an eval input holds no gold entities."""
    return [{key: row[key] for key in INPUT_FIELDS if key in row} for row in rows]


def check_unique_ids(rows: list[dict], name: str) -> None:
    ids = [row["segment_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate segment_id")


def check_subset(subset: list[dict], full: list[dict], name: str) -> None:
    """A derived subset must be rows of the full input with identical text, so its predictions can be sliced."""
    full_text = {row["segment_id"]: row["text"] for row in full}
    for row in subset:
        if full_text.get(row["segment_id"]) != row["text"]:
            raise ValueError(f"{name}: {row['segment_id']} is not a row of its full input")


def verify_inputs(config: dict, input_dir: Path) -> dict[str, list[dict]]:
    """Load every locked eval input, checking SHA-256, row count, unique ids and subset membership."""
    loaded: dict[str, list[dict]] = {}
    for tier in TIERS:
        for name, spec in config["eval_inputs"].get(tier, {}).items():
            path = Path(input_dir) / spec["file"]
            digest = sha256_file(path)
            if digest != spec["sha256"]:
                raise ValueError(f"{name}: SHA-256 {digest} != locked {spec['sha256']}")
            rows = read_jsonl(path)
            if len(rows) != spec["rows"]:
                raise ValueError(f"{name}: {len(rows)} rows != locked {spec['rows']}")
            if any("entities" in row for row in rows):
                raise ValueError(f"{name}: eval input carries gold entities")
            check_unique_ids(rows, name)
            loaded[name] = rows
    for tier in TIERS:
        for name, spec in config["eval_inputs"].get(tier, {}).items():
            if spec.get("subset_of"):
                check_subset(loaded[name], loaded[spec["subset_of"]], name)
    return loaded


def gliner_run_plan(config: dict) -> list[dict]:
    """One run per (system, input, context mode). Subset inputs are sliced from their full run, not re-run."""
    plan = config["runs"]["gliner"]
    systems = config["systems"]
    runs = []
    ablation = config.get("context_ablation") or {}
    for tier in plan["tiers"]:
        for input_name, spec in config["eval_inputs"][tier].items():
            if spec.get("subset_of"):
                continue
            for system_name in plan["systems"]:
                system = systems[system_name]
                modes = [system["context_mode"]]
                if system_name == ablation.get("system") and tier in ablation.get("tiers", []):
                    modes += list(ablation["modes"])
                for mode in modes:
                    runs.append(
                        {
                            "run_id": f"{tier}/{input_name}/{system_name}__{mode}",
                            "tier": tier,
                            "input": input_name,
                            "system": system_name,
                            "context_mode": mode,
                            "thresholds": dict(system["thresholds"]),
                            "label_style": system["label_style"],
                        }
                    )
    return runs


def subset_runs(config: dict, tiers: list[str]) -> list[dict]:
    """The derived subset files: which full input each subset input is sliced from."""
    out = []
    for tier in tiers:
        for name, spec in config["eval_inputs"][tier].items():
            if spec.get("subset_of"):
                out.append({"tier": tier, "input": name, "subset_of": spec["subset_of"]})
    return out


def slice_predictions(full_preds: list[dict], subset_rows: list[dict]) -> list[dict]:
    by_id = {row["segment_id"]: row for row in full_preds}
    return [by_id[row["segment_id"]] for row in subset_rows]


def write_sha256sums(out_dir: Path, name: str = "SHA256SUMS.txt") -> Path:
    """`sha256sum -c` compatible list of every file under out_dir except the list itself."""
    out_dir = Path(out_dir)
    lines = [
        f"{sha256_file(path)}  {path.relative_to(out_dir).as_posix()}"
        for path in sorted(out_dir.rglob("*"))
        if path.is_file() and path.name != name
    ]
    target = out_dir / name
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return target
