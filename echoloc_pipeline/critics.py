"""Deterministic plan checks and score aggregation for corpus construction."""

from __future__ import annotations

import math
import re
from typing import Any


SPEC_DIMENSIONS = ("schema", "coverage", "context", "legal_control")
AUDIO_DIMENSIONS = ("affect", "intensity", "transition", "identity", "content", "naturalness")
AUDIO_HARD_DIMENSIONS = ("identity", "content", "naturalness")
AUDIO_HARD_FAILURES = ("content", "identity", "corruption", "intelligibility")
GENDERS = ("Male", "Female")
AGES = ("Child", "Teen", "Young_Adult", "Middle_Aged", "Senior")
LEVELS = ("Level_1_Subtle", "Level_2_Mild", "Level_3_Strong", "Level_4_Extreme")

_SCRIPT_MARKUP = re.compile(
    r"[\[(（【][^\n)\]）】]*[\])）】]|<[^>\n]+>|\x60|"
    r"^\s*(?:(?:AI|Assistant|AI助手|助手|旁白|动作)\s*[:：]|#{1,6}\s|[-*]\s)",
    re.IGNORECASE | re.MULTILINE,
)
_QUOTED_TARGET = re.compile(
    r"""(?:\b(?:say|read|repeat)\s*[:：]?|(?:朗读|播报|说|读|念)\s*[:：])\s*"""
    r"""(?:"(.+)"|'(.+)'|“(.+)”|‘(.+)’|「(.+)」|『(.+)』)\s*$""",
    re.IGNORECASE | re.DOTALL,
)


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def delivery_instruction(fields: dict[str, Any], language: str | None) -> str:
    keys = ("instruct_zh", "instruct_en") if language == "zh" else ("instruct_en", "instruct_zh")
    for key in keys:
        value = fields.get(key)
        if _has_text(value):
            return value.strip()
    return ""


def _compact(text: str) -> str:
    return "".join(text.split()).casefold()


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number")
    return numeric


def _bounded(value: Any, name: str, low: float = 0.0, high: float = 1.0) -> float:
    number = _number(value, name)
    if not low <= number <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return number


def _on_unit_interval(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def validate_plan(response_row: dict[str, Any]) -> list[str]:
    """Report structural, transcript and control issues before calling a judge.

    The response transcript uses audio_content or response_text. The ordered
    sample_text values must reconstruct it exactly, including boundary spaces.
    Context and acoustic suitability are assessed by the respective judges.
    """
    if not isinstance(response_row, dict):
        raise ValueError("response_row must be an object")
    reasons = []
    language = response_row.get("language")
    query_type = response_row.get("query_type")
    if query_type not in ("dialogue", "instruction"):
        reasons.append("invalid_query_type")
    visible_query = response_row.get("visible_query")
    query_text = visible_query.get("text") if isinstance(visible_query, dict) else None
    if not _has_text(query_text):
        reasons.append("missing_visible_query_text")
    transcript = response_row.get("audio_content", response_row.get("response_text"))
    if not _has_text(transcript):
        reasons.append("missing_response_transcript")
    if "audio_content" in response_row and "response_text" in response_row:
        if response_row["audio_content"] != response_row["response_text"]:
            reasons.append("conflicting_response_transcripts")

    control = response_row.get(
        "response_generated_control", response_row.get("final_generated_control")
    )
    if "response_generated_control" in response_row and "final_generated_control" in response_row:
        if response_row["response_generated_control"] != response_row["final_generated_control"]:
            reasons.append("conflicting_control_objects")
    if not isinstance(control, dict):
        return reasons + ["missing_control_object"]

    overall = control.get("Global")
    if not isinstance(overall, dict):
        reasons.append("missing_Global")
    else:
        if overall.get("Gender") not in GENDERS:
            reasons.append("Global_invalid_Gender")
        if overall.get("Age") not in AGES:
            reasons.append("Global_invalid_Age")
        if not delivery_instruction(overall, language):
            reasons.append("Global_missing_style_description")

    spans = control.get("Control")
    if not isinstance(spans, list) or not spans:
        return reasons + ["missing_Control_spans"]
    if len(spans) > 4:
        reasons.append("too_many_Control_spans")
    sample_texts = []
    for i, span in enumerate(spans):
        prefix = f"Control_{i}"
        if not isinstance(span, dict):
            reasons.append(f"{prefix}_must_be_object")
            continue
        sample_text = span.get("sample_text")
        if not _has_text(sample_text):
            reasons.append(f"{prefix}_missing_sample_text")
        else:
            sample_texts.append(sample_text)
            if _SCRIPT_MARKUP.search(sample_text):
                reasons.append(f"{prefix}_sample_text_contains_action_or_markup")
        if not _has_text(span.get("emotion")):
            reasons.append(f"{prefix}_missing_emotion")
        if span.get("level") not in LEVELS:
            reasons.append(f"{prefix}_invalid_level")
        if not delivery_instruction(span, language):
            reasons.append(f"{prefix}_missing_delivery_instruction")
        vad = span.get("vad_coordinates")
        if not (
            isinstance(vad, list) and len(vad) == 3 and all(_on_unit_interval(value) for value in vad)
        ):
            reasons.append(f"{prefix}_invalid_vad")
        if "intensity" in span and not _on_unit_interval(span["intensity"]):
            reasons.append(f"{prefix}_invalid_intensity")

    if len(sample_texts) == len(spans) and _has_text(transcript):
        if "".join(sample_texts) != transcript:
            reasons.append("spans_do_not_cover_response_transcript")
    if _has_text(query_text) and _has_text(transcript):
        if _compact(transcript) == _compact(query_text):
            if query_type == "dialogue":
                reasons.append("dialogue_response_repeats_visible_query")
            elif query_type == "instruction":
                reasons.append("instruction_response_repeats_full_instruction")
        elif query_type == "instruction":
            quoted = _QUOTED_TARGET.search(query_text)
            if quoted:
                target = next(value for value in quoted.groups() if value is not None)
                if _compact(transcript) != _compact(target):
                    reasons.append("instruction_response_differs_from_quoted_target")
    return reasons


def _aggregate(
    scores: dict[str, Any] | None, policy: dict[str, Any], dimensions: tuple[str, ...]
) -> tuple[dict[str, float], float, float, str | None]:
    if not isinstance(scores, dict) or not isinstance(policy, dict):
        raise ValueError("scores and policy must be objects")
    scale = policy.get("scale")
    if not isinstance(scale, (list, tuple)) or len(scale) != 2:
        raise ValueError("policy.scale must contain [min, max]")
    low, high = (_number(value, "policy.scale") for value in scale)
    width = high - low
    if width <= 0 or not math.isfinite(width):
        raise ValueError("policy.scale must have a positive, finite width")

    raw_weights = policy.get("weights")
    if not isinstance(raw_weights, dict) or set(raw_weights) != set(dimensions):
        raise ValueError(f"policy.weights must contain exactly {', '.join(dimensions)}")
    weights = {key: _bounded(raw_weights[key], f"policy.weights.{key}") for key in dimensions}
    total_weight = math.fsum(weights.values())
    if not math.isclose(total_weight, 1.0, abs_tol=1e-9, rel_tol=0):
        raise ValueError("policy.weights must sum to 1")
    threshold = _bounded(policy.get("threshold"), "policy.threshold")

    normalized = {
        key: (_bounded(scores.get(key), f"scores.{key}", low, high) - low) / width
        for key in dimensions
    }
    score = math.fsum(normalized[key] * weights[key] for key in dimensions) / total_weight
    diagnosis = scores.get("diagnosis")
    if diagnosis is not None and not isinstance(diagnosis, str):
        raise ValueError("scores.diagnosis must be a string or null")
    return normalized, min(1.0, score), threshold, diagnosis


def check_spec(
    response_row: dict[str, Any], spec_scores: dict[str, Any] | None, policy: dict[str, Any]
) -> dict[str, Any]:
    """Gate the plan on local checks, full schema and coverage, and the weighted score."""
    reasons = validate_plan(response_row)
    if reasons:
        return {"accepted": False, "score": None, "reasons": reasons, "dimensions": {}, "diagnosis": None}
    dimensions, score, threshold, diagnosis = _aggregate(spec_scores, policy, SPEC_DIMENSIONS)
    reasons = [f"{key}_below_required_1" for key in ("schema", "coverage") if dimensions[key] < 1]
    if score < threshold:
        reasons.append("spec_score_below_threshold")
    return {
        "accepted": not reasons,
        "score": score,
        "reasons": reasons,
        "dimensions": dimensions,
        "diagnosis": diagnosis,
    }


def score_audio(audio_scores: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Gate one complete synthesized candidate using six judge scores and explicit flags."""
    dimensions, score, threshold, diagnosis = _aggregate(audio_scores, policy, AUDIO_DIMENSIONS)
    raw_minima = policy.get("hard_minima")
    if not isinstance(raw_minima, dict) or set(raw_minima) != set(AUDIO_HARD_DIMENSIONS):
        raise ValueError(f"policy.hard_minima must contain exactly {', '.join(AUDIO_HARD_DIMENSIONS)}")
    minima = {key: _bounded(raw_minima[key], f"policy.hard_minima.{key}") for key in AUDIO_HARD_DIMENSIONS}

    flags = audio_scores.get("hard_failures")
    if not isinstance(flags, list) or any(key not in AUDIO_HARD_FAILURES for key in flags):
        raise ValueError(
            f"scores.hard_failures must list zero or more of {', '.join(AUDIO_HARD_FAILURES)}"
        )
    reasons = [f"severe_{key}" for key in AUDIO_HARD_FAILURES if key in flags]
    reasons.extend(
        f"{key}_below_hard_minimum" for key in AUDIO_HARD_DIMENSIONS if dimensions[key] < minima[key]
    )
    if score < threshold:
        reasons.append("audio_score_below_threshold")
    return {
        "accepted": not reasons,
        "score": score,
        "reasons": reasons,
        "dimensions": dimensions,
        "diagnosis": diagnosis,
    }
