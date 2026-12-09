"""Canonical emotion labels for serialized Thinker control spans."""

from __future__ import annotations

CANONICAL_EMOTIONS = (
    "neutral", "happy", "sad", "angry", "afraid", "disgusted",
    "surprised", "calm", "excited", "anxious", "disappointed", "pleading",
)

CHINESE_LABELS = {
    "中性": "neutral",
    "开心": "happy",
    "悲伤": "sad",
    "愤怒": "angry",
    "害怕": "afraid",
    "厌恶": "disgusted",
    "惊讶": "surprised",
    "平静": "calm",
    "兴奋": "excited",
    "焦虑": "anxious",
    "失望": "disappointed",
    "恳求": "pleading",
}


def canonical_emotion(label: object) -> str | None:
    if not isinstance(label, str):
        return None
    normalized = label.strip().casefold()
    if normalized in CANONICAL_EMOTIONS:
        return normalized
    return CHINESE_LABELS.get(normalized)
