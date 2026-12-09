"""Serialize approved Global/Control records into offline Thinker targets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from echoloc_pipeline.critics import delivery_instruction

from .manifests import indexed_rows, provenance_fields

EMO_TOKEN = "<|EMO_CHANGE|>"


def instruction(fields: dict, language: str) -> str:
    value = delivery_instruction(fields, language)
    if not value:
        raise ValueError("each control requires an English or Chinese instruction")
    return value


def normalize_instruction(text: str) -> str:
    """Remove imperative prefixes from the text passed to the Thinker."""
    text = re.sub(r"^\s*请(用|使用|以)?", "", text).strip()
    text = re.sub(r"^\s*以", "", text).strip()
    text = re.sub(r"，?进行(表达|朗读|演绎)\s*$", "", text).strip()
    return re.sub(r"^\s*(please\s+)?(use|with|in)\s+", "", text, flags=re.I).strip()


def has_emotion_change(controls: list[dict]) -> bool:
    emotions = [str(seg.get("emotion", "")).strip().lower() for seg in controls]
    levels = [str(seg.get("level", "")).strip() for seg in controls]
    if len(set(emotions)) > 1 or len(set(levels)) > 1:
        return True
    vad = [seg.get("vad_coordinates") for seg in controls]
    for left, right in zip(vad, vad[1:]):
        if left is not None and right is not None:
            if max(abs(a - b) for a, b in zip(left, right)) >= 0.25:
                return True
    return False


def serialize(row: dict) -> dict:
    qid = row.get("qid")
    language = row.get("language")
    if not isinstance(qid, str) or not qid.strip() or language not in ("en", "zh"):
        raise ValueError("required qid and language (en or zh)")

    control = row.get("final_generated_control") or row.get("response_generated_control") or row.get("generated_control")
    if not isinstance(control, dict):
        raise ValueError("expected a response control object")
    global_fields, controls = control.get("Global"), control.get("Control")
    if not isinstance(global_fields, dict) or not isinstance(controls, list) or not controls:
        raise ValueError("expected a Global object and a non-empty Control array")

    segments = []
    for seg in controls:
        if not isinstance(seg, dict):
            raise ValueError("each control segment must be an object")
        text = seg.get("sample_text")
        if not isinstance(text, str) or not text.strip() or EMO_TOKEN in text or "<EMO_CHANGE>" in text:
            raise ValueError("each sample_text must be a non-empty transcript without marker tokens")
        vad = seg.get("vad_coordinates")
        if vad is not None and (
            not isinstance(vad, list)
            or len(vad) != 3
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in vad)
        ):
            raise ValueError("vad_coordinates must contain three numbers in [0, 1]")
        delivery = normalize_instruction(instruction(seg, language))
        if not delivery:
            raise ValueError("empty delivery instruction after normalization")
        segments.append({"instruct": delivery, "txt": text})

    transcript_parts = [seg["txt"] for seg in segments]
    transcript = "".join(transcript_parts)
    for field in ("audio_content", "response_text"):
        if field in row and row[field] != transcript:
            raise ValueError(f"Control.sample_text spans must concatenate to {field} exactly")
    change = has_emotion_change(controls)
    if change:
        separator = f" {EMO_TOKEN} " if language == "en" else EMO_TOKEN
        transcript = separator.join(part.strip() for part in transcript_parts)

    flow = (" Then " if language == "en" else "；随后").join(seg["instruct"] for seg in segments)
    global_instruct = instruction(global_fields, language)
    style = (" " if language == "en" else "；").join((global_instruct, flow))
    return {
        "qid": qid,
        "query_type": row.get("query_type"),
        "language": language,
        "need_emochange": change,
        "segments": segments,
        "combined": {"instruct": style, "txt": transcript},
        "combined_no_speaker": {"instruct": flow, "txt": transcript},
        "source_query": row.get("visible_query"),
        "generation": {"method": "deterministic_from_response_control"},
        **provenance_fields(row),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    try:
        rows = indexed_rows(args.input)
        if not rows:
            parser.error("no records found")
        targets = []
        for qid, row in rows.items():
            try:
                targets.append(serialize(row))
            except ValueError as err:
                parser.error(f"{args.input}: {qid}: {err}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as dest:
            for target in targets:
                dest.write(json.dumps(target, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError) as err:
        parser.error(str(err))
    print(f"Serialized {len(targets)} target(s) to {args.output}")


if __name__ == "__main__":
    main()
