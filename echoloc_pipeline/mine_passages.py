#!/usr/bin/env python3
"""Mine bounded, chapter-aware text passages with stable source provenance.

The input is a JSONL manifest. Each row names one local text file using a path
relative to the manifest and declares either ``self_authored: true`` or a
``rights_ref``. This tool has no network or model integration.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


MAX_PASSAGE_CHARS = 5000
CHINESE_CHAPTER_RE = re.compile(
    r"^第\s*[0-9零〇一二三四五六七八九十百千万两]+\s*[章节回卷部].{0,60}$"
)
ENGLISH_CHAPTER_RE = re.compile(r"^chapter\s+\w+(?:\s*[:：.\-].*)?$", re.IGNORECASE)
NAMED_CHAPTER_RE = re.compile(r"^(?:序章|前言|正文|尾声|后记|终章)$")
DIALOGUE_COLON_RE = re.compile(r"[\u4e00-\u9fff]{1,8}[：:][“\"]?")
EMOTION_CUES = (
    "哭", "笑", "怒", "吼", "喊", "骂", "叹", "哽咽", "颤抖", "害怕", "紧张",
    "惊喜", "失望", "绝望", "委屈", "得意", "冷笑", "温柔", "严肃", "激动",
    "平静", "不舍", "焦急", "嘲讽", "威胁", "哀求",
)


class ManifestError(ValueError):
    """Raised when the source manifest or its local paths are invalid."""


@dataclass(frozen=True)
class Source:
    source_id: str
    source_group: str
    input_path: str
    path: Path
    rights_ref: str | None
    self_authored: bool


def _required_text(row: dict[str, Any], key: str, label: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ManifestError(f"{label}: {key} must be a nonempty trimmed string")
    return value


def _load_manifest(path: Path) -> list[Source]:
    manifest = path.resolve(strict=True)
    root = manifest.parent
    sources: list[Source] = []
    seen_ids: set[str] = set()

    with manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            label = f"{manifest.name}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{label}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ManifestError(f"{label}: each row must be a JSON object")

            source_id = _required_text(row, "source_id", label)
            source_group = _required_text(row, "source_group", label)
            input_path = _required_text(row, "input_path", label)
            relative = Path(input_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ManifestError(f"{label}: input_path must stay relative to the manifest")

            self_authored = row.get("self_authored") is True
            if "self_authored" in row and not self_authored:
                raise ManifestError(f"{label}: self_authored must be true when provided")
            rights_ref = _required_text(row, "rights_ref", label) if "rights_ref" in row else None
            if self_authored == (rights_ref is not None):
                raise ManifestError(
                    f"{label}: provide exactly one of self_authored=true or a nonempty rights_ref"
                )

            if source_id in seen_ids:
                raise ManifestError(f"{label}: duplicate source_id {source_id!r}")
            seen_ids.add(source_id)

            try:
                source_file = (root / relative).resolve(strict=True)
                source_file.relative_to(root)
            except (OSError, ValueError) as exc:
                raise ManifestError(f"{label}: input_path must resolve to a file under the manifest directory") from exc
            if not source_file.is_file():
                raise ManifestError(f"{label}: input_path is not a file")

            sources.append(
                Source(
                    source_id=source_id,
                    source_group=source_group,
                    input_path=relative.as_posix(),
                    path=source_file,
                    rights_ref=rights_ref,
                    self_authored=self_authored,
                )
            )
    if not sources:
        raise ManifestError(f"{manifest.name}: manifest must contain at least one source")
    return sources


def _normalize_line(line: str) -> str:
    return " ".join(line.replace("\u3000", " ").split())


def _chapter_heading(line: str) -> str | None:
    if CHINESE_CHAPTER_RE.fullmatch(line) or ENGLISH_CHAPTER_RE.fullmatch(line) or NAMED_CHAPTER_RE.fullmatch(line):
        return line
    return None


@dataclass(frozen=True)
class ChapterText:
    title: str
    text: str
    line_numbers: tuple[int, ...]
    line_starts: tuple[int, ...]


def _chapters(text: str) -> Iterator[ChapterText]:
    title = ""
    lines: list[str] = []
    line_numbers: list[int] = []

    def make_chapter() -> ChapterText | None:
        if not lines:
            return None
        starts: list[int] = []
        position = 0
        for line in lines:
            starts.append(position)
            position += len(line) + 1
        return ChapterText(title, "\n".join(lines), tuple(line_numbers), tuple(starts))

    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = _normalize_line(raw_line)
        if not line:
            continue
        heading = _chapter_heading(line)
        if heading is not None:
            chapter = make_chapter()
            if chapter is not None:
                yield chapter
            title = heading
            lines = []
            line_numbers = []
            continue
        lines.append(line)
        line_numbers.append(line_number)

    chapter = make_chapter()
    if chapter is not None:
        yield chapter


def salience_score(text: str, target_chars: int = 1800) -> float:
    """Score dialogue and affect cues for review prioritization, not filtering."""
    quote_score = text.count("“") * 2.0 + text.count("”") + text.count('"')
    punctuation_score = text.count("！") * 1.3 + text.count("？") * 1.1 + text.count("……") * 1.5
    affect_score = sum(text.count(cue) for cue in EMOTION_CUES) * 1.8
    dialogue_score = len(DIALOGUE_COLON_RE.findall(text)) * 1.2
    length_penalty = abs(len(text) - target_chars) / 1200.0
    return round(quote_score + punctuation_score + affect_score + dialogue_score - length_penalty, 6)


def _preferred_end(text: str, start: int, limit: int) -> int:
    if limit >= len(text):
        return len(text)
    minimum = start + max(1, (limit - start) * 2 // 3)
    newline = text.rfind("\n", minimum, limit + 1)
    if newline >= minimum:
        return newline
    space = text.rfind(" ", minimum, limit + 1)
    if space >= minimum:
        return space
    return limit


def _line_span(chapter: ChapterText, start: int, end: int) -> list[int]:
    first = max(0, bisect.bisect_right(chapter.line_starts, start) - 1)
    last = max(0, bisect.bisect_right(chapter.line_starts, max(start, end - 1)) - 1)
    return [chapter.line_numbers[first], chapter.line_numbers[last]]


def _passages_for_chapter(
    source: Source,
    source_sha256: str,
    chapter: ChapterText,
    first_index: int,
    max_chars: int,
    overlap_chars: int,
) -> Iterator[dict[str, Any]]:
    start = 0
    index = first_index
    text = chapter.text
    while start < len(text):
        end = _preferred_end(text, start, min(start + max_chars, len(text)))
        visible_start = start
        visible_end = end
        while visible_start < visible_end and text[visible_start].isspace():
            visible_start += 1
        while visible_end > visible_start and text[visible_end - 1].isspace():
            visible_end -= 1
        passage_text = text[visible_start:visible_end]
        if passage_text:
            lines = _line_span(chapter, visible_start, visible_end)
            identity = "\0".join((
                source.source_id, source.input_path, chapter.title,
                str(lines[0]), str(visible_start), str(visible_end), passage_text,
            ))
            row: dict[str, Any] = {
                "passage_id": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20],
                "source_id": source.source_id,
                "source_group": source.source_group,
                "input_path": source.input_path,
                "source_sha256": source_sha256,
                "chapter": chapter.title,
                "passage_index": index,
                "line_span": lines,
                "chapter_char_span": [visible_start, visible_end],
                "salience_score": salience_score(passage_text, max_chars),
                "text": passage_text,
            }
            if source.self_authored:
                row["self_authored"] = True
            else:
                row["rights_ref"] = source.rights_ref
            yield row
            index += 1

        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap_chars)
        start = next_start


def mine_passages(manifest_path: Path, max_chars: int, overlap_chars: int, max_passages: int) -> list[dict[str, Any]]:
    if not 80 <= max_chars <= MAX_PASSAGE_CHARS:
        raise ManifestError(f"max_chars must be between 80 and {MAX_PASSAGE_CHARS}")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ManifestError("overlap_chars must be nonnegative and smaller than max_chars")
    if max_passages < 1:
        raise ManifestError("max_passages must be at least 1")

    output: list[dict[str, Any]] = []
    for source in _load_manifest(manifest_path):
        raw = source.path.read_bytes()
        source_sha256 = hashlib.sha256(raw).hexdigest()
        decoded = raw.decode("utf-8-sig", errors="replace")
        next_index = 0
        for chapter in _chapters(decoded):
            for passage in _passages_for_chapter(
                source, source_sha256, chapter, next_index, max_chars, overlap_chars
            ):
                output.append(passage)
                next_index += 1
                if len(output) >= max_passages:
                    return output
    return output


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL source manifest")
    parser.add_argument("--output", type=Path, required=True, help="JSONL passage output")
    parser.add_argument("--max-chars", type=_positive_int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=120)
    parser.add_argument("--max-passages", type=_positive_int, default=500)
    args = parser.parse_args(argv)

    try:
        passages = mine_passages(args.manifest, args.max_chars, args.overlap_chars, args.max_passages)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            for passage in passages:
                handle.write(json.dumps(passage, ensure_ascii=False) + "\n")
    except (OSError, ManifestError) as exc:
        parser.error(str(exc))

    print(f"wrote {len(passages)} bounded passages to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
