"""Serialize approved Global/Control records into offline Thinker targets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from echoloc_pipeline.critics import delivery_instruction
from echoloc_pipeline.emotions import canonical_emotion

from .manifests import indexed_rows, is_fixture_record, provenance_fields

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


def format_paper_plan(plan: dict) -> str:
    """Write the line-oriented STYLE, TEXT and SPAN target."""
    def single_line(value: str) -> str:
        return value.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")

    lines = [f"<STYLE> {single_line(plan['style'])}", f"<TEXT> {single_line(plan['text'])}"]
    for index, span in enumerate(plan["spans"], 1):
        quoted_text = json.dumps(span["text"], ensure_ascii=False)
        vad = ",".join(str(value) for value in span["vad"])
        lines.append(
            f"<SPAN id={index} text={quoted_text} emotion={span['emotion']} "
            f"VAD=({vad}) intensity={span['intensity']}>"
        )
        if span.get("transition"):
            lines.append(EMO_TOKEN)
    return "\n".join(lines)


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
    labels: list[str] = []
    paper_spans = []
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
        intensity = seg.get("intensity")
        if intensity is not None and (type(intensity) not in (int, float) or not 0 <= intensity <= 1):
            raise ValueError("intensity must be a number in [0, 1]")
        delivery = normalize_instruction(instruction(seg, language))
        if not delivery:
            raise ValueError("empty delivery instruction after normalization")
        segments.append({"instruct": delivery, "txt": text})
        label = seg.get("emotion")
        canonical = canonical_emotion(label)
        # Older controls may use free-text labels. Preserve the compact target.
        labels.append(canonical or (label.strip().casefold() if isinstance(label, str) else ""))
        if canonical is not None and vad is not None and intensity is not None:
            paper_spans.append({"text": text, "emotion": canonical, "vad": vad, "intensity": intensity})

    transcript_parts = [seg["txt"] for seg in segments]
    transcript = "".join(transcript_parts)
    for field in ("audio_content", "response_text"):
        if field in row and row[field] != transcript:
            raise ValueError(f"Control.sample_text spans must concatenate to {field} exactly")
    transitions = [bool(left and right and left != right) for left, right in zip(labels, labels[1:])]
    separator = f" {EMO_TOKEN} " if language == "en" else EMO_TOKEN
    marked_parts = [transcript_parts[0]]
    for index, (transition, part) in enumerate(zip(transitions, transcript_parts[1:])):
        if transition:
            marked_parts[-1] = marked_parts[-1].rstrip()
            marked_parts.extend((separator, part.lstrip()))
            if len(paper_spans) == len(segments):
                paper_spans[index]["transition"] = 1
        else:
            marked_parts.append(part)
    marked_text = "".join(marked_parts)

    flow = (" Then " if language == "en" else "；随后").join(seg["instruct"] for seg in segments)
    global_instruct = instruction(global_fields, language)
    style = (" " if language == "en" else "；").join((global_instruct, flow))
    result = {
        "qid": qid,
        "query_type": row.get("query_type"),
        "language": language,
        "need_emochange": any(transitions),
        "segments": segments,
        "combined": {"instruct": style, "txt": marked_text},
        "combined_no_speaker": {"instruct": flow, "txt": marked_text},
        "source_query": row.get("visible_query"),
        "generation": {"method": "deterministic_from_response_control"},
        **provenance_fields(row),
    }
    if len(paper_spans) == len(segments):
        result["paper_plan"] = {"style": style, "text": transcript, "spans": paper_spans}
    if is_fixture_record(row):
        result["fixture_scores"] = True
    return result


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
