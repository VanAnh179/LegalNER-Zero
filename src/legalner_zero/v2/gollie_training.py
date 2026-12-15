"""Stdlib prompt/SFT builders, hard-negative empty retention, label masking, and span projection for LegalGoLLIE-Zero."""

from __future__ import annotations

from collections import Counter
import json
import random

from legalner_zero.score import LABELS
from legalner_zero.v2.guideline_schema import (
    build_gollie_zero_shot_messages,
    parse_json_entity_response,
    verify_zero_shot_purity,
)
from legalner_zero.v2.guideline_verifier import _resolve_overlaps, verify_and_calibrate_span
from legalner_zero.v2.selective_context import CONTEXT_MODES


def format_gollie_target_json(entities: list[dict]) -> str:
    """Serialize gold/silver entities into deterministic compact JSON for QLoRA SFT targets."""
    ordered = sorted(
        (
            {"text": e["text"], "label": e["label"]}
            for e in entities
            if e.get("label") in LABELS and isinstance(e.get("text"), str) and e["text"].strip()
        ),
        key=lambda item: (item["text"], item["label"]),
    )
    # Preserve source order when start/end offsets exist.
    if entities and all(isinstance(e.get("start"), int) and isinstance(e.get("end"), int) for e in entities):
        ordered = [
            {"text": e["text"], "label": e["label"]}
            for e in sorted(entities, key=lambda x: (int(x["start"]), int(x["end"]), str(x["label"])))
            if e.get("label") in LABELS and isinstance(e.get("text"), str) and e["text"].strip()
        ]
    return json.dumps({"entities": ordered}, ensure_ascii=False)


def build_gollie_messages_for_context(row: dict, *, context_mode: str = "heading_only") -> list[dict[str, str]]:
    """Build strict K=0 GoLLIE messages respecting the requested context ablation mode."""
    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"Unsupported context_mode {context_mode!r}; expected one of {CONTEXT_MODES}")
    heading = row.get("heading", "") if context_mode in ("heading_only", "full_b", "selective_gating") else ""
    before = row.get("before", "") if context_mode in ("neighbors_only", "full_b", "selective_gating") else ""
    after = row.get("after", "") if context_mode in ("neighbors_only", "full_b", "selective_gating") else ""
    messages = build_gollie_zero_shot_messages(
        row["text"],
        heading=heading,
        before=before,
        after=after,
    )
    verify_zero_shot_purity(messages)
    return messages


def build_gollie_sft_example(
    row: dict,
    *,
    context_mode: str = "heading_only",
    high_weight: float = 1.0,
    medium_weight: float = 0.5,
) -> dict:
    """Build one strict K=0 SFT example with verified prompt purity and tier-based sample weight."""
    prompt_messages = build_gollie_messages_for_context(row, context_mode=context_mode)
    entities = list(row.get("entities", []))
    hard_negatives = list(row.get("hard_negatives", []))
    target_json = format_gollie_target_json(entities)

    if entities:
        weights = [high_weight if e.get("consensus_tier", "high") == "high" else medium_weight for e in entities]
        sample_weight = round(sum(weights) / len(weights), 6)
    else:
        sample_weight = high_weight

    return {
        "segment_id": row["segment_id"],
        "sample_id": row.get("sample_id", ""),
        "domain": row.get("domain", ""),
        "text": row["text"],
        "prompt_messages": prompt_messages,
        "target_json": target_json,
        "messages": [*prompt_messages, {"role": "assistant", "content": target_json}],
        "sample_weight": sample_weight,
        "is_empty": len(entities) == 0,
        "has_hard_negatives": len(hard_negatives) > 0,
        "hard_negative_count": len(hard_negatives),
        "entity_count": len(entities),
    }


def build_gollie_sft_dataset(
    rows: list[dict],
    *,
    context_mode: str = "heading_only",
    high_weight: float = 1.0,
    medium_weight: float = 0.5,
    keep_all_empty: bool = True,
    max_plain_empty_ratio: float | None = None,
    seed: int = 20261213,
) -> tuple[list[dict], dict]:
    """Build strict 0-shot SFT dataset while ALWAYS retaining 100% of empty segments containing hard_negatives."""
    positives: list[dict] = []
    empty_with_hn: list[dict] = []
    plain_empty: list[dict] = []

    label_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()

    for row in rows:
        if not row.get("text", "").strip():
            continue
        example = build_gollie_sft_example(
            row,
            context_mode=context_mode,
            high_weight=high_weight,
            medium_weight=medium_weight,
        )
        for ent in row.get("entities", []):
            if ent.get("label") in LABELS:
                label_counts[ent["label"]] += 1
                tier_counts[ent.get("consensus_tier", "high")] += 1
        if not example["is_empty"]:
            positives.append(example)
        elif example["has_hard_negatives"]:
            empty_with_hn.append(example)
        else:
            plain_empty.append(example)

    rng = random.Random(seed)
    if keep_all_empty or max_plain_empty_ratio is None:
        kept_plain_empty = list(plain_empty)
    else:
        cap = int(round(len(positives) * max_plain_empty_ratio))
        kept_plain_empty = rng.sample(plain_empty, min(cap, len(plain_empty)))

    # Hard invariant: every empty segment containing hard_negatives is always retained.
    dataset = positives + empty_with_hn + kept_plain_empty
    rng.shuffle(dataset)

    stats = {
        "context_mode": context_mode,
        "total_input_segments": len(rows),
        "total_sft_examples": len(dataset),
        "positive_segments": len(positives),
        "empty_with_hard_negatives_total": len(empty_with_hn),
        "empty_with_hard_negatives_kept": len(empty_with_hn),
        "plain_empty_total": len(plain_empty),
        "plain_empty_kept": len(kept_plain_empty),
        "purity_verified_prompts": len(dataset),
        "entities_by_label": {lab: label_counts[lab] for lab in LABELS},
        "entities_by_tier": dict(sorted(tier_counts.items())),
        "total_hard_negatives_in_empty": sum(ex["hard_negative_count"] for ex in empty_with_hn),
    }
    return dataset, stats


def mask_prompt_labels(
    full_input_ids: list[int],
    prompt_len: int,
    *,
    ignore_index: int = -100,
) -> list[int]:
    """Mask prompt tokens with -100 so QLoRA computes loss strictly on the assistant JSON completion."""
    if prompt_len < 0 or prompt_len > len(full_input_ids):
        raise ValueError(f"Invalid prompt_len {prompt_len} for sequence length {len(full_input_ids)}")
    return [ignore_index] * prompt_len + list(full_input_ids[prompt_len:])


def decode_and_project_gollie_output(
    raw_output: str,
    source_text: str,
    *,
    apply_view3: bool = False,
    is_document_header: bool = False,
) -> list[dict]:
    """Decode GoLLIE JSON output and project verbatim spans back to [start, end) character offsets."""
    parsed = parse_json_entity_response(raw_output, source_text)
    if not apply_view3:
        return [
            {
                "start": int(e["start"]),
                "end": int(e["end"]),
                "text": source_text[int(e["start"]) : int(e["end"])],
                "label": e["label"],
            }
            for e in parsed
        ]

    calibrated: list[dict] = []
    seen: set[tuple[int, int, str]] = set()
    for ent in parsed:
        verdict = verify_and_calibrate_span(
            source_text,
            int(ent["start"]),
            int(ent["end"]),
            ent["label"],
            is_document_header=is_document_header,
        )
        if verdict["status"] == "rejected":
            continue
        span = verdict["span"]
        key = (span["start"], span["end"], span["label"])
        if key in seen:
            continue
        seen.add(key)
        calibrated.append({**span, "votes": 1})

    kept, _ = _resolve_overlaps(calibrated)
    return [
        {
            "start": int(e["start"]),
            "end": int(e["end"]),
            "text": source_text[int(e["start"]) : int(e["end"])],
            "label": e["label"],
        }
        for e in kept
    ]
