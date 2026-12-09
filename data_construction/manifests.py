from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict


Row = Dict[str, Any]
VSTYLE_MARKER = re.compile(r"v[\W_]*style", re.IGNORECASE)
PROVENANCE_KEYS = {
    "id", "qid", "source", "dataset", "source_dataset", "source_event",
    "source_group", "source_kind", "source_ref", "source_query_candidate",
    "source_id", "passage_id",
    "source_query", "visible_query", "audio_path", "query_audio_path",
    "query_audio_control_path", "metadata_path", "novel_file", "chunk_id", "input_path", "rights_ref",
    "qc", "coverage_tags", "generation", "prompt_version", "path",
}
SOURCE_FIELDS = (
    "source_id", "source_group", "source_sha256", "passage_id",
    "input_path", "self_authored", "rights_ref",
)


class ManifestError(ValueError):
    """The input manifests disagree or contain an invalid record."""


def required_text(row: Row, key: str, label: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ManifestError(f"{label}: expected nonempty trimmed {key}")
    return value


def is_fixture_record(row: Row) -> bool:
    if row.get("fixture_scores") is True:
        return True
    for field in ("audio_ref", "response_audio_ref"):
        ref = row.get(field)
        if isinstance(ref, str) and ref.startswith("fixture:"):
            return True
    return False


def check_provenance(value: Any, label: str) -> None:
    if isinstance(value, dict):
        for key in PROVENANCE_KEYS.intersection(value):
            check_provenance(value[key], label)
    elif isinstance(value, list):
        for item in value:
            check_provenance(item, label)
    elif isinstance(value, str) and VSTYLE_MARKER.search(value):
        raise ManifestError(f"{label}: VStyle marker in provenance")


def provenance_fields(row: Row) -> Row:
    """Carry source identifiers and declared rights between stages."""
    result = {
        key: row[key] for key in ("source_group", "source_kind", "source_ref")
        if key in row
    }
    source = row.get("source")
    if isinstance(source, dict):
        result["source"] = {key: source[key] for key in SOURCE_FIELDS if key in source}
    return result


def indexed_rows(path: Path) -> dict[str, Row]:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            label = f"{path.name}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{label}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ManifestError(f"{label}: expected a JSON object")
            qid = required_text(row, "qid", label)
            if qid in rows:
                raise ManifestError(f"{label}: duplicate qid {qid!r}")
            check_provenance(row, label)
            rows[qid] = row
    return rows


def read_allowlist(path: Path) -> dict[str, Row]:
    rows = indexed_rows(path)
    if not rows:
        raise ManifestError("allowlist is empty")
    split_by_group = {}
    for qid, row in rows.items():
        split = required_text(row, "split", qid)
        group = required_text(row, "source_group", qid)
        kind = required_text(row, "source_kind", qid)
        if split not in {"train", "val"}:
            raise ManifestError(f"{qid}: split must be train or val")
        if kind not in {"self_authored", "synthetic", "licensed_corpus"}:
            raise ManifestError(f"{qid}: unsupported source_kind")
        if kind == "licensed_corpus":
            required_text(row, "source_ref", qid)
        if split != split_by_group.setdefault(group, split):
            raise ManifestError(f"source_group {group!r} spans train and val")
    return rows


def read_aligned_rows(path: Path, allowlist: dict[str, Row], *, complete: bool = True) -> dict[str, Row]:
    rows = indexed_rows(path)
    unexpected = rows.keys() - allowlist.keys()
    if unexpected:
        raise ManifestError(f"{path.name}: unapproved qid {min(unexpected)!r}")
    missing = allowlist.keys() - rows.keys()
    if complete and missing:
        raise ManifestError(f"{path.name}: missing approved qid {min(missing)!r}")
    for qid, row in rows.items():
        for key in ("split", "source_group", "source_kind"):
            if key in row and row[key] != allowlist[qid][key]:
                raise ManifestError(f"{path.name}: {qid!r} conflicts with allowlist on {key}")
        source = row.get("source")
        if isinstance(source, dict) and "source_group" in source:
            if source["source_group"] != allowlist[qid]["source_group"]:
                raise ManifestError(f"{path.name}: {qid!r} conflicts with allowlist on source.source_group")
        if "source_ref" in row and row["source_ref"] != allowlist[qid].get("source_ref"):
            raise ManifestError(f"{path.name}: {qid!r} conflicts with allowlist on source_ref")
    return rows


def write_outputs(
    out_dir: Path, tables: dict[str, list[Row]], summary: Row
) -> None:
    if out_dir.exists() or out_dir.is_symlink():
        raise ManifestError(f"output directory already exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".echoloc-", dir=out_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "output"
        staged.mkdir()
        for filename, rows in tables.items():
            with (staged / filename).open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        (staged / "manifest.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staged.rename(out_dir)
