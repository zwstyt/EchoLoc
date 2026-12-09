"""Build aligned export manifests from construction-time Critic decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

from echoloc_pipeline.critics import validate_plan

from .manifests import (
    ManifestError, Row, is_fixture_record, provenance_fields, read_aligned_rows, read_allowlist,
    required_text, write_outputs,
)


def aligned_metadata(qid: str, assignment: Row, *rows: Row) -> Row:
    metadata = {}
    source = {}
    for row in (assignment, *rows):
        if "source" in row and not isinstance(row["source"], dict):
            raise ManifestError(f"{qid}: source metadata must be an object")
        fields = provenance_fields(row)
        for key, value in fields.pop("source", {}).items():
            if key in source and source[key] != value:
                raise ManifestError(f"{qid}: conflicting source.{key} across manifests")
            source[key] = value
        fields.update({key: row[key] for key in ("split", "language", "query_type") if key in row})
        if "visible_query" in row:
            visible = row["visible_query"]
            if not isinstance(visible, dict):
                raise ManifestError(f"{qid}: visible_query must be an object")
            fields["visible_query.text"] = required_text(visible, "text", qid)
        for key, value in fields.items():
            if key in metadata and metadata[key] != value:
                raise ManifestError(f"{qid}: conflicting {key} across manifests")
            metadata[key] = value
    if source.get("source_group", assignment["source_group"]) != assignment["source_group"]:
        raise ManifestError(f"{qid}: source.source_group conflicts with allowlist")
    if metadata.get("source_ref") != assignment.get("source_ref"):
        raise ManifestError(f"{qid}: source_ref conflicts with allowlist")
    if source:
        metadata["source"] = source
    return provenance_fields(metadata)


def run(args: argparse.Namespace) -> None:
    allowlist = read_allowlist(args.allowlist)
    decisions = read_aligned_rows(args.decisions, allowlist)
    audio = read_aligned_rows(args.query_audio, allowlist, complete=False)
    approved = []
    query_audio = []
    controls = []
    counts = {"train": 0, "val": 0}
    has_fixtures = False
    for qid, decision in sorted(decisions.items()):
        plan = decision.get("plan")
        selected = decision.get("selected")
        fixture = any(isinstance(row, dict) and is_fixture_record(row) for row in (decision, plan, selected))
        if fixture and not getattr(args, "allow_fixtures", False):
            raise ManifestError(f"{qid}: simulated demo decision requires --allow-fixtures")
        has_fixtures |= fixture
        accepted = decision.get("accepted")
        if accepted is False:
            continue
        if accepted is not True:
            raise ManifestError(f"{qid}: decision.accepted must be a boolean")

        if not isinstance(plan, dict) or plan.get("qid") != qid:
            raise ManifestError(f"{qid}: accepted plan must have the decision's qid")
        if plan.get("language") not in ("en", "zh"):
            raise ManifestError(f"{qid}: accepted plan needs a supported language")
        problems = validate_plan(plan)
        if problems:
            raise ManifestError(f"{qid}: invalid accepted plan ({', '.join(problems)})")

        if not isinstance(selected, dict) or selected.get("accepted") is not True:
            raise ManifestError(f"{qid}: accepted decision must select an accepted render")
        response_ref = required_text(selected, "audio_ref", qid)
        if plan.get("response_audio_ref", response_ref) != response_ref:
            raise ManifestError(f"{qid}: response_audio_ref conflicts with selected audio_ref")

        audio_row = audio.get(qid)
        if audio_row is None:
            raise ManifestError(f"{qid}: missing query audio for accepted plan")
        required_text(audio_row, "query_audio_path", qid)
        if audio_row.get("query_audio_control_path"):
            required_text(audio_row, "query_audio_control_path", qid)
        assignment = allowlist[qid]
        controls.append({
            **plan,
            **aligned_metadata(qid, assignment, decision, plan, audio_row),
            "split": assignment["split"],
            "response_audio_ref": response_ref,
            **({"fixture_scores": True} if fixture else {}),
        })
        approved.append(assignment)
        query_audio.append(audio_row)
        counts[assignment["split"]] += 1

    summary = {"accepted": len(approved), "rejected": len(decisions) - len(approved), "counts": counts}
    if has_fixtures:
        summary["fixture_scores"] = True
    write_outputs(
        args.out_dir,
        {
            "allowlist.jsonl": approved,
            "query_audio.jsonl": query_audio,
            "response_controls.jsonl": controls,
        },
        summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("allowlist", "decisions", "query-audio", "out-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--allow-fixtures", action="store_true", help="Permit simulated decisions in a demo export.")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
