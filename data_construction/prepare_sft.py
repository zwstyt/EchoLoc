from __future__ import annotations

import argparse
import re
from pathlib import Path, PureWindowsPath

from .manifests import (
    ManifestError, Row, is_fixture_record, provenance_fields, read_aligned_rows, read_allowlist,
    required_text, write_outputs,
)
from .serialize_controls import EMO_TOKEN, format_paper_plan, serialize


def normalize_emo_change(text: str, language: str) -> str:
    text = text.replace("<EMO_CHANGE>", EMO_TOKEN)
    replacement = f" {EMO_TOKEN} " if language == "en" else EMO_TOKEN
    text = re.sub(r"\s*<\|EMO_CHANGE\|>\s*", replacement, text)
    return re.sub(r" {2,}", " ", text).strip() if language == "en" else text.strip()


def local_asset(root: Path, raw_path: str, qid: str) -> Path:
    relative = Path(raw_path)
    if relative.is_absolute() or PureWindowsPath(raw_path).drive or "\\" in raw_path:
        raise ManifestError(f"{qid}: expected an asset-root-relative file path")
    if ".." in relative.parts or "://" in raw_path:
        raise ManifestError(f"{qid}: expected an asset-root-relative file path")
    asset = (root / relative).resolve()
    if root not in asset.parents or not asset.is_file():
        raise ManifestError(f"{qid}: missing asset or asset outside --asset-root")
    return asset


def build_sample(
    qid: str, audio: Row, response: Row, target: Row, asset_root: Path, *, target_format: str = "style-text"
) -> tuple[Row, Path]:
    language = required_text(target, "language", qid)
    query_type = required_text(target, "query_type", qid)
    if language not in {"en", "zh"} or query_type not in {"dialogue", "instruction"}:
        raise ManifestError(f"{qid}: unsupported language or query_type")
    for row in (audio, response):
        if row.get("language", language) != language or row.get("query_type", query_type) != query_type:
            raise ManifestError(f"{qid}: language or query_type mismatch across manifests")
    combined = target.get("combined")
    if not isinstance(combined, dict):
        raise ManifestError(f"{qid}: target needs a combined object")
    style = required_text(combined, "instruct", qid)
    text = normalize_emo_change(required_text(combined, "txt", qid), language)

    candidate = response.get("source_query_candidate")
    from_candidate = candidate.get("visible_query") if isinstance(candidate, dict) else None
    visible = response.get("visible_query") or from_candidate or target.get("source_query")
    if not isinstance(visible, dict):
        raise ManifestError(f"{qid}: response needs a visible_query object")
    query = required_text(visible, "text", qid)
    target_query = target.get("source_query")
    if target_query is not None:
        if isinstance(target_query, dict):
            target_query = target_query.get("text")
        if target_query != query:
            raise ManifestError(f"{qid}: target query differs from the approved response query")

    separator = " " if language == "en" else ""
    inferred_response = re.sub(r" *" + re.escape(EMO_TOKEN) + r" *", separator, text).strip()
    response_text = response.get("audio_content", response.get("response_text", inferred_response))
    source_event = response.get("source_event") or ""
    if not isinstance(response_text, str) or not response_text.strip() or not isinstance(source_event, str):
        raise ManifestError(f"{qid}: response transcript and source_event must be strings")

    control_fields = ("final_generated_control", "response_generated_control", "generated_control")
    paper_plan = None
    if any(field in response for field in control_fields):
        expected_target = serialize({**response, "language": language})
        expected_text = normalize_emo_change(expected_target["combined"]["txt"], language)
        if text != expected_text:
            raise ManifestError(f"{qid}: target text differs from the approved response control")
        if style != expected_target["combined"]["instruct"]:
            raise ManifestError(f"{qid}: target style differs from the approved response control")
        paper_plan = expected_target.get("paper_plan")
    elif " ".join(inferred_response.split()) != " ".join(response_text.split()):
        raise ManifestError(f"{qid}: target text differs from the approved response transcript")

    if target_format == "paper":
        if paper_plan is None:
            raise ManifestError(f"{qid}: paper target requires a canonical emotion, VAD and intensity on every approved span")
        answer = format_paper_plan(paper_plan)
    else:
        answer = f"Style: {style}\n\nText: {text}"

    audio_path = local_asset(asset_root, required_text(audio, "query_audio_path", qid), qid)
    control_path = ""
    if audio.get("query_audio_control_path"):
        local_control = local_asset(asset_root, required_text(audio, "query_audio_control_path", qid), qid)
        control_path = local_control.relative_to(asset_root).as_posix()
    return {
        "id": qid,
        "task": "novel_query_emochange",
        "audio_url": audio_path.relative_to(asset_root).as_posix(),
        "language": language,
        "ability": f"novel/{query_type}",
        "query_type": query_type,
        "answer": answer,
        "thinking": "",
        "qid": qid,
        "source_query": query,
        "query_audio_control_path": control_path,
        "oracle_response_text": response_text,
        "source_event": source_event,
        "emo_change_spacing_rule": "en:space_around; zh:no_space_around",
        **provenance_fields(response),
    }, audio_path


def run(args: argparse.Namespace) -> None:
    allowlist = read_allowlist(args.allowlist)
    audio = read_aligned_rows(args.query_audio, allowlist)
    response = read_aligned_rows(args.response_controls, allowlist)
    target = read_aligned_rows(args.thinker_targets, allowlist)
    asset_root = args.asset_root.resolve()
    if not asset_root.is_dir():
        raise ManifestError("--asset-root must point to a directory")
    splits: dict[str, list[Row]] = {"train": [], "val": []}
    split_by_audio = {}
    target_format = getattr(args, "target_format", "style-text")
    has_fixtures = False
    for qid, row in sorted(allowlist.items()):
        fixture = any(is_fixture_record(record) for record in (row, audio[qid], response[qid], target[qid]))
        if fixture and not getattr(args, "allow_fixtures", False):
            raise ManifestError(f"{qid}: simulated demo sample requires --allow-fixtures")
        has_fixtures |= fixture
        sample, audio_path = build_sample(
            qid, audio[qid], response[qid], target[qid], asset_root, target_format=target_format,
        )
        if fixture:
            sample["fixture_scores"] = True
        split = row["split"]
        if split != split_by_audio.setdefault(audio_path, split):
            raise ManifestError(f"{qid}: the same audio file appears in train and val")
        splits[split].append({**sample, **provenance_fields(row)})
    summary = {
        "counts": {split: len(rows) for split, rows in splits.items()},
        "split_method": "source_group_allowlist",
    }
    if has_fixtures:
        summary["fixture_scores"] = True
    if target_format == "paper":
        summary["target_format"] = target_format
    write_outputs(
        args.out_dir,
        {f"{split}.jsonl": rows for split, rows in splits.items()},
        summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Join approved construction records and export Thinker SFT JSONL.")
    for flag in ("allowlist", "query-audio", "response-controls", "thinker-targets", "asset-root", "out-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--allow-fixtures", action="store_true", help="Permit explicitly marked demo samples.")
    parser.add_argument(
        "--target-format", choices=("style-text", "paper"), default="style-text",
        help="Choose the compact Style/Text answer or the paper's line-oriented plan.",
    )
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
