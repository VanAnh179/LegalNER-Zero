"""LegalNER-Zero v2: Pure Zero-Shot Bilingual Distillation and Legal NER/EA-MT utilities."""

from .data_prep import (
    bio_tokens_to_char_spans,
    is_near_duplicate,
    map_intlawner_records,
    map_pap_ner_records,
    normalize_for_dedup,
    prepare_silver_candidates,
)
from .guideline_schema import (
    ZERO_SHOT_GUIDELINE_SPEC,
    build_gollie_zero_shot_messages,
    build_teacher_zero_shot_messages,
    parse_json_entity_response,
    verify_zero_shot_purity,
)
from .guideline_verifier import (
    aggregate_triview_consensus,
    verify_and_calibrate_span,
    verify_bilingual_match,
)
from .selective_context import (
    CONTEXT_MODES,
    build_context_input,
    merge_selective_predictions,
    needs_context_trigger,
)
from .structure_v2 import extract_clean_heading, parse_v2, segment_document_v2

__version__ = "2.0.0-zero-shot"

__all__ = [
    "__version__",
    "CONTEXT_MODES",
    "ZERO_SHOT_GUIDELINE_SPEC",
    "aggregate_triview_consensus",
    "bio_tokens_to_char_spans",
    "build_context_input",
    "build_gollie_zero_shot_messages",
    "build_teacher_zero_shot_messages",
    "extract_clean_heading",
    "is_near_duplicate",
    "map_intlawner_records",
    "map_pap_ner_records",
    "merge_selective_predictions",
    "needs_context_trigger",
    "normalize_for_dedup",
    "parse_json_entity_response",
    "parse_v2",
    "prepare_silver_candidates",
    "segment_document_v2",
    "verify_and_calibrate_span",
    "verify_bilingual_match",
    "verify_zero_shot_purity",
]
