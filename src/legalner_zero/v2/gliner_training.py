"""Stdlib data preparation, class balancing, hard-negative alignment, and threshold tuning for LegalGLiNER-Zero."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from legalner_zero.score import LABELS, score as exact_score
from legalner_zero.v2.guideline_schema import parse_json_entity_response
from legalner_zero.v2.guideline_verifier import _resolve_overlaps, verify_and_calibrate_span


LABEL_STYLES: dict[str, dict[str, str]] = {
    "en_desc": {
        "CO_QUAN": "government agency or official organization",
        "VAN_BAN": "Vietnamese legal document citation or treaty name",
    },
    "vi_desc": {
        "CO_QUAN": "cơ quan nhà nước hoặc tổ chức chính thức",
        "VAN_BAN": "văn bản quy phạm pháp luật hoặc điều ước quốc tế",
    },
    "canonical": {
        "CO_QUAN": "CO_QUAN",
        "VAN_BAN": "VAN_BAN",
    },
}

TRAIN_MODES = ("mono", "biling", "full")
FORBIDDEN_EVAL_PATH_MARKERS = ("dev40", "dev_sample_40", "test120", "test_sample_120")

# Matches GLiNER's default word/punctuation splitter with exact character offsets.
_GLINER_TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_not_human_eval_split(
    path: Path,
    rows: list[dict],
    forbidden_files: tuple[Path, ...] = (
        Path("data/annotations/dev_sample_40.jsonl"),
        Path("data/annotations/test_sample_120.jsonl"),
    ),
) -> None:
    """Enforce N_train_human = 0 and N_val_human = 0: never train or tune on dev40/test120."""
    lowered = path.as_posix().lower()
    for marker in FORBIDDEN_EVAL_PATH_MARKERS:
        if marker in lowered:
            raise ValueError(f"Zero-shot purity violation: refusing human eval split path {path}")
    row_sample_ids = {r.get("sample_id") for r in rows if r.get("sample_id")}
    if not row_sample_ids:
        return
    for fpath in forbidden_files:
        if not fpath.is_file():
            continue
        forbidden_ids = set()
        with fpath.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    if item.get("sample_id"):
                        forbidden_ids.add(item["sample_id"])
        overlap = sorted(row_sample_ids & forbidden_ids)
        if overlap:
            raise ValueError(f"Zero-shot purity violation: {path.name} overlaps {fpath.name} sample_ids {overlap[:5]}")


def get_label_maps(label_style: str = "en_desc") -> tuple[dict[str, str], dict[str, str]]:
    if label_style not in LABEL_STYLES:
        raise ValueError(f"Unsupported label_style {label_style!r}; expected one of {tuple(LABEL_STYLES)}")
    to_text = dict(LABEL_STYLES[label_style])
    to_canonical = {v: k for k, v in to_text.items()}
    return to_text, to_canonical


def aggregate_mono_consensus(
    vi_text: str,
    view1_runs: list[list[dict]],
    *,
    min_votes: int = 2,
    is_document_header: bool = False,
) -> list[dict]:
    """Monolingual ablation consensus: View 1 majority vote + View 3 calibration, NO View 2 weights or hard negatives."""
    if not view1_runs:
        raise ValueError("view1_runs must contain at least one run")

    vote_counts: Counter[tuple[int, int, str]] = Counter()
    for run in view1_runs:
        seen_in_run: set[tuple[int, int, str]] = set()
        for pred in run:
            verdict = verify_and_calibrate_span(
                vi_text,
                pred["start"],
                pred["end"],
                pred["label"],
                is_document_header=is_document_header,
            )
            if verdict["status"] == "rejected":
                continue
            span = verdict["span"]
            key = (span["start"], span["end"], span["label"])
            if key not in seen_in_run:
                seen_in_run.add(key)
                vote_counts[key] += 1

    total_runs = len(view1_runs)
    candidates: list[dict] = []
    for (start, end, label), votes in sorted(vote_counts.items()):
        if votes < min_votes:
            continue
        candidates.append(
            {
                "start": start,
                "end": end,
                "text": vi_text[start:end],
                "label": label,
                "votes": votes,
                "vote_ratio": round(votes / total_runs, 4),
                "bilingual_matched": False,
                "bilingual_score": 0.0,
                "en_gloss": "",
                "consensus_tier": "mono",
                "sample_weight": 1.0,
            }
        )

    kept, _ = _resolve_overlaps(candidates)
    return kept


def build_silver_mono_from_raw_runs(
    candidates: list[dict],
    raw_run_rows: list[dict],
    *,
    split: str = "train",
    min_votes: int = 2,
) -> tuple[list[dict], dict]:
    """Build M1-mono silver JSONL offline from saved View 1 raw runs (0 GPU seconds)."""
    split_raw = [r for r in raw_run_rows if r.get("split") == split]
    if [r["segment_id"] for r in split_raw] != [r["segment_id"] for r in candidates]:
        raise ValueError(f"view1_raw_runs ({split}) segment_ids/order do not match candidates")

    mono_rows: list[dict] = []
    label_counts: Counter[str] = Counter()
    for cand, raw_row in zip(candidates, split_raw, strict=True):
        text = cand["text"]
        if "raw_text" in raw_row:
            seg_runs = [parse_json_entity_response(raw, text) for raw in raw_row["raw_text"]]
        else:
            seg_runs = raw_row["runs"]
        entities = aggregate_mono_consensus(
            text,
            seg_runs,
            min_votes=min_votes,
            is_document_header=str(cand.get("section_id", "")).endswith(":preamble"),
        )
        for ent in entities:
            label_counts[ent["label"]] += 1
        mono_rows.append(
            {
                "segment_id": cand["segment_id"],
                "sample_id": cand["sample_id"],
                "domain": cand["domain"],
                "heading": cand.get("heading", ""),
                "text": text,
                "entities": entities,
                "hard_negatives": [],
            }
        )

    stats = {
        "split": split,
        "mode": "M1-mono",
        "segments": len(mono_rows),
        "segments_with_entities": sum(1 for r in mono_rows if r["entities"]),
        "entities_total": sum(label_counts.values()),
        "entities_by_label": {lab: label_counts[lab] for lab in LABELS},
        "uniform_sample_weight": 1.0,
        "hard_negatives_included": 0,
        "gpu_seconds": 0.0,
    }
    return mono_rows, stats


def tokenize_with_offsets(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    tokens: list[str] = []
    offsets: list[tuple[int, int]] = []
    for match in _GLINER_TOKEN_RE.finditer(text):
        tokens.append(match.group(0))
        offsets.append((match.start(), match.end()))
    return tokens, offsets


def char_span_to_token_span(
    char_start: int,
    char_end: int,
    token_offsets: list[tuple[int, int]],
) -> tuple[int, int] | None:
    """Map character interval [char_start, char_end) to inclusive token indices [tok_start, tok_end]."""
    if char_start >= char_end or not token_offsets:
        return None
    tok_start: int | None = None
    tok_end: int | None = None
    for idx, (ts, te) in enumerate(token_offsets):
        if te <= char_start:
            continue
        if ts >= char_end:
            break
        if tok_start is None:
            tok_start = idx
        tok_end = idx
    if tok_start is None or tok_end is None:
        return None
    return tok_start, tok_end


def compute_entity_weight(
    entity: dict,
    *,
    mode: str,
    high_weight: float = 1.0,
    medium_weight: float = 0.5,
    van_ban_weight: float = 2.0,
) -> float:
    if mode not in TRAIN_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {TRAIN_MODES}")
    if mode == "mono":
        return 1.0
    tier = entity.get("consensus_tier", "high")
    base_weight = high_weight if tier == "high" else medium_weight
    if mode == "full" and entity.get("label") == "VAN_BAN":
        return round(base_weight * van_ban_weight, 6)
    return round(base_weight, 6)


def build_gliner_training_record(
    row: dict,
    *,
    mode: str = "full",
    label_style: str = "en_desc",
    high_weight: float = 1.0,
    medium_weight: float = 0.5,
    van_ban_weight: float = 2.0,
    hard_neg_weight: float = 1.5,
    max_width: int = 12,
) -> dict:
    """Convert one silver row into a GLiNER training record with tier weights, class balance, and hard negatives."""
    if mode not in TRAIN_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {TRAIN_MODES}")
    label_to_text, _ = get_label_maps(label_style)
    text = row["text"]
    tokens, offsets = tokenize_with_offsets(text)

    ner: list[list] = []
    span_weights: list[float] = []
    positive_keys: set[tuple[int, int, str]] = set()
    aligned_entities = 0
    dropped_entities = 0
    has_van_ban = False

    for ent in row.get("entities", []):
        label = ent.get("label")
        if label not in label_to_text:
            continue
        tok_span = char_span_to_token_span(int(ent["start"]), int(ent["end"]), offsets)
        if tok_span is None:
            dropped_entities += 1
            continue
        ts, te = tok_span
        label_text = label_to_text[label]
        key = (ts, te, label_text)
        if key in positive_keys:
            continue
        positive_keys.add(key)
        ner.append([ts, te, label_text])
        w = compute_entity_weight(
            ent,
            mode=mode,
            high_weight=high_weight,
            medium_weight=medium_weight,
            van_ban_weight=van_ban_weight,
        )
        span_weights.append(w)
        aligned_entities += 1
        if label == "VAN_BAN":
            has_van_ban = True

    hard_negatives: list[dict] = []
    if mode == "full" and hard_neg_weight > 0.0:
        seen_hn: set[tuple[int, int, str]] = set()
        for hn in row.get("hard_negatives", []):
            label = hn.get("label")
            if label not in label_to_text:
                continue
            tok_span = char_span_to_token_span(int(hn["start"]), int(hn["end"]), offsets)
            if tok_span is None:
                continue
            ts, te = tok_span
            if (te - ts + 1) > max_width:
                continue
            label_text = label_to_text[label]
            key = (ts, te, label_text)
            # Never penalize a span that matches an accepted positive entity.
            if key in positive_keys or key in seen_hn:
                continue
            seen_hn.add(key)
            hard_negatives.append(
                {
                    "tok_start": ts,
                    "tok_end": te,
                    "label": label,
                    "label_text": label_text,
                    "negative_type": hn.get("negative_type", "unknown"),
                }
            )

    if span_weights:
        sample_weight = round(sum(span_weights) / len(span_weights), 6)
    elif hard_negatives:
        sample_weight = round(min(1.0, high_weight), 6)
    else:
        sample_weight = 1.0

    return {
        "segment_id": row["segment_id"],
        "sample_id": row.get("sample_id", ""),
        "domain": row.get("domain", ""),
        "text": text,
        "tokenized_text": tokens,
        "token_offsets": offsets,
        "ner": ner,
        "span_weights": span_weights,
        "sample_weight": sample_weight,
        "hard_negatives": hard_negatives,
        "has_van_ban": has_van_ban,
        "aligned_entities": aligned_entities,
        "dropped_entities": dropped_entities,
    }


def build_gliner_training_dataset(
    rows: list[dict],
    *,
    mode: str = "full",
    label_style: str = "en_desc",
    high_weight: float = 1.0,
    medium_weight: float = 0.5,
    van_ban_weight: float = 2.0,
    van_ban_oversample: int = 2,
    hard_neg_weight: float = 1.5,
    max_width: int = 12,
    seed: int = 20261213,
) -> tuple[list[dict], dict]:
    """Convert silver rows into GLiNER training examples with optional VAN_BAN oversampling in full mode."""
    base_records = [
        build_gliner_training_record(
            row,
            mode=mode,
            label_style=label_style,
            high_weight=high_weight,
            medium_weight=medium_weight,
            van_ban_weight=van_ban_weight,
            hard_neg_weight=hard_neg_weight,
            max_width=max_width,
        )
        for row in rows
        if row.get("text", "").strip()
    ]

    label_to_text, text_to_label = get_label_maps(label_style)
    before_counts = Counter(text_to_label[item[2]] for rec in base_records for item in rec["ner"])
    hn_before = sum(len(rec["hard_negatives"]) for rec in base_records)
    hn_by_type = Counter(hn["negative_type"] for rec in base_records for hn in rec["hard_negatives"])

    records = list(base_records)
    oversampled_added = 0
    if mode == "full" and van_ban_oversample > 1:
        vb_records = [rec for rec in base_records if rec["has_van_ban"]]
        for _ in range(van_ban_oversample - 1):
            for rec in vb_records:
                records.append(dict(rec))
                oversampled_added += 1

    rng = random.Random(seed)
    rng.shuffle(records)

    after_counts = Counter(text_to_label[item[2]] for rec in records for item in rec["ner"])
    stats = {
        "mode": mode,
        "label_style": label_style,
        "labels": list(label_to_text.values()),
        "base_segments": len(base_records),
        "total_training_examples": len(records),
        "van_ban_oversampled_added": oversampled_added,
        "entities_before_balance": {lab: before_counts[lab] for lab in LABELS},
        "entities_after_balance": {lab: after_counts[lab] for lab in LABELS},
        "dropped_unaligned_entities": sum(rec["dropped_entities"] for rec in base_records),
        "hard_negatives_aligned_base": hn_before,
        "hard_negatives_by_type_base": dict(sorted(hn_by_type.items())),
        "high_weight": high_weight if mode != "mono" else 1.0,
        "medium_weight": medium_weight if mode != "mono" else 1.0,
        "van_ban_weight": van_ban_weight if mode == "full" else 1.0,
        "hard_neg_weight": hard_neg_weight if mode == "full" else 0.0,
    }
    return records, stats


def augment_rows_with_lowercase(
    rows: list[dict],
    *,
    ratio: float = 0.25,
    seed: int = 20261213,
) -> tuple[list[dict], dict]:
    """Append deterministic lowercase copies of `ratio` of rows (0-0-0 pure, exact char-offset preservation)."""
    if ratio <= 0.0:
        return list(rows), {"lowercase_ratio": 0.0, "lowercase_added": 0, "skipped_length_change": 0}

    # Filter rows whose `.lower()` preserves exact string length (guards rare Unicode multi-char lowercase expansions).
    eligible = [i for i, r in enumerate(rows) if len(r.get("text", "").lower()) == len(r.get("text", ""))]
    # Stratify selection by entity presence so entity-bearing and empty segments keep the same ratio.
    pos_idx = [i for i in eligible if r_has_ent(rows[i])]
    neg_idx = [i for i in eligible if not r_has_ent(rows[i])]

    rng = random.Random(seed)
    n_pos = min(len(pos_idx), int(round(len(pos_idx) * ratio)))
    n_neg = min(len(neg_idx), int(round(len(neg_idx) * ratio)))
    chosen = sorted(rng.sample(pos_idx, n_pos) + rng.sample(neg_idx, n_neg))

    augmented = list(rows)
    added = 0
    for idx in chosen:
        src = rows[idx]
        low_text = src["text"].lower()
        low_ents = [
            {**e, "text": low_text[int(e["start"]) : int(e["end"])]}
            for e in src.get("entities", [])
        ]
        low_hns = [
            {**h, "text": low_text[int(h["start"]) : int(h["end"])]}
            for h in src.get("hard_negatives", [])
        ]
        augmented.append(
            {
                **src,
                "segment_id": f"{src['segment_id']}__lower",
                "heading": str(src.get("heading", "")).lower(),
                "text": low_text,
                "entities": low_ents,
                "hard_negatives": low_hns,
                "is_lowercase_aug": True,
            }
        )
        added += 1

    return augmented, {
        "lowercase_ratio": ratio,
        "lowercase_added": added,
        "lowercase_added_positive": n_pos,
        "lowercase_added_empty": n_neg,
        "skipped_length_change": len(rows) - len(eligible),
    }


def r_has_ent(row: dict) -> bool:
    return bool(row.get("entities"))


def resolve_batch_span_weights(
    batch_records: list[dict],
    id_to_classes: dict[int, str] | list[dict[int, str]] | None,
    *,
    max_len: int,
    max_width: int,
    num_classes: int,
    hard_neg_weight: float = 0.0,
) -> tuple[list[tuple[int, int, int, int, float]], list[tuple[int, int, int, int, float]]]:
    """Resolve exact per-span (b, tok_start, width, cls_idx, weight) coordinates from collator id_to_classes.

    GLiNER uses 1-based class IDs in ``id_to_classes`` (index ``cid - 1`` along the last axis of ``logits``).
    Mapping every positive span and every hard-negative span through the batch's own ``id_to_classes``
    guarantees exact label alignment (even if a collator reorders classes) and eliminates cross-sample
    or cross-class weight spillover.
    """
    if id_to_classes is None:
        raise ValueError("id_to_classes from GLiNER collator is required to align per-span weights and hard negatives")

    positive_updates: list[tuple[int, int, int, int, float]] = []
    hard_negative_updates: list[tuple[int, int, int, int, float]] = []

    for b_idx, rec in enumerate(batch_records):
        if isinstance(id_to_classes, list):
            if b_idx >= len(id_to_classes):
                break
            mapping = id_to_classes[b_idx]
        else:
            mapping = id_to_classes
        if not mapping:
            continue

        cls_to_idx: dict[str, int] = {}
        for cid, label_name in mapping.items():
            idx = int(cid) - 1
            if 0 <= idx < num_classes:
                cls_to_idx[str(label_name)] = idx

        ner_items = rec.get("ner", [])
        span_weights = rec.get("span_weights", [])
        if len(span_weights) != len(ner_items):
            raise ValueError(
                f"Record {rec.get('segment_id', b_idx)!r} has {len(ner_items)} ner spans "
                f"but {len(span_weights)} span_weights"
            )

        positive_coords: set[tuple[int, int, int]] = set()
        for (ts_raw, te_raw, label_text), weight in zip(ner_items, span_weights, strict=True):
            ts = int(ts_raw)
            te = int(te_raw)
            width = te - ts
            cls_idx = cls_to_idx.get(str(label_text))
            if cls_idx is None or not (0 <= ts < max_len and 0 <= width < max_width):
                continue
            positive_coords.add((ts, width, cls_idx))
            positive_updates.append((b_idx, ts, width, cls_idx, float(weight)))

        if hard_neg_weight > 0.0:
            hn_weight = 1.0 + float(hard_neg_weight)
            seen_hn: set[tuple[int, int, int]] = set()
            for hn in rec.get("hard_negatives", []):
                ts = int(hn["tok_start"])
                te = int(hn["tok_end"])
                width = te - ts
                cls_idx = cls_to_idx.get(str(hn["label_text"]))
                if cls_idx is None or not (0 <= ts < max_len and 0 <= width < max_width):
                    continue
                coord = (ts, width, cls_idx)
                if coord in positive_coords or coord in seen_hn:
                    continue
                seen_hn.add(coord)
                hard_negative_updates.append((b_idx, ts, width, cls_idx, hn_weight))

    return positive_updates, hard_negative_updates


def tune_per_label_thresholds(
    gold_map: dict[str, set[tuple[int, int, str]]],
    scored_predictions: dict[str, list[dict]],
    *,
    threshold_grid: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
) -> dict:
    """Tune tau_CO_QUAN and tau_VAN_BAN independently on silver_dev to maximize exact F1."""
    best_thresholds: dict[str, float] = {}
    best_per_label: dict[str, dict] = {}

    for label in LABELS:
        best_tau = 0.50
        best_f1 = -1.0
        best_metrics: dict = {}
        for tau in threshold_grid:
            pred_map = {
                sid: {
                    (int(p["start"]), int(p["end"]), p["label"])
                    for p in scored_predictions.get(sid, [])
                    if p.get("label") == label and float(p.get("score", 0.0)) >= tau
                }
                for sid in gold_map
            }
            metrics = exact_score(gold_map, pred_map)[label]
            f1 = metrics["f1"] if metrics["f1"] is not None else 0.0
            if f1 > best_f1 or (f1 == best_f1 and abs(tau - 0.50) < abs(best_tau - 0.50)):
                best_f1 = f1
                best_tau = float(tau)
                best_metrics = metrics
        best_thresholds[label] = best_tau
        best_per_label[label] = best_metrics

    combined_pred = {
        sid: {
            (int(p["start"]), int(p["end"]), p["label"])
            for p in scored_predictions.get(sid, [])
            if p.get("label") in best_thresholds and float(p.get("score", 0.0)) >= best_thresholds[p["label"]]
        }
        for sid in gold_map
    }
    combined = exact_score(gold_map, combined_pred)
    tp = sum(combined[lab]["tp"] for lab in LABELS)
    fp = sum(combined[lab]["fp"] for lab in LABELS)
    fn = sum(combined[lab]["fn"] for lab in LABELS)
    p_val = tp / (tp + fp) if (tp + fp) else 0.0
    r_val = tp / (tp + fn) if (tp + fn) else 0.0
    f1_val = 2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) else 0.0

    return {
        "thresholds": best_thresholds,
        "per_label": best_per_label,
        "micro": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(p_val, 6),
            "recall": round(r_val, 6),
            "f1": round(f1_val, 6),
        },
    }
