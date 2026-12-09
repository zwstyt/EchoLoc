"""Load a caller-visible calibration policy from JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_policy(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        policy = json.load(handle)
    if not isinstance(policy, dict):
        raise ValueError("policy file must contain a JSON object")
    return policy
