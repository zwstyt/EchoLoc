"""Apply Spec and Audio Critics in a bounded, dual-path construction loop."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
import json
from math import dist
import os
from pathlib import Path
import tempfile
from typing import Any

from .critics import check_spec, delivery_instruction, score_audio, validate_plan

PATHS = ("custom", "design")


def control_key(plan: dict) -> tuple[str, str, tuple[float, ...]]:
    control = plan.get("final_generated_control") or plan["response_generated_control"]
    voice = control["Global"]
    timbre = voice.get("Persona") or delivery_instruction(voice, plan["language"])
    fingerprint = sha256(" ".join(str(timbre).casefold().split()).encode("utf-8")).hexdigest()
    vad = [span["vad_coordinates"] for span in control["Control"]]
    return plan["language"], fingerprint, tuple(round(sum(axis) / len(vad), 2) for axis in zip(*vad))


class FailureMemory:
    """Index repeated terminal failures without retaining text or audio."""

    def __init__(self, capacity: int = 50_000, top_k: int = 8, path: Path | None = None):
        if type(capacity) is not int or capacity < 1 or type(top_k) is not int or top_k < 1:
            raise ValueError("capacity and top_k must be positive integers")
        self.capacity = capacity
        self.top_k = top_k
        self.path = path
        self.revision = 0
        self.entries: dict[tuple, dict] = {}
        if path is not None and path.exists():
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                        key = (item["language"], item["timbre"], tuple(item["vad"]))
                        entry = {
                            "reasons": item["reasons"],
                            "frequency": item["frequency"],
                            "recorded_at": item["recorded_at"],
                        }
                        if (
                            key[0] not in ("en", "zh")
                            or not isinstance(key[1], str)
                            or len(key[2]) != 3
                            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in key[2])
                            or type(entry["frequency"]) is not int or entry["frequency"] < 1
                            or type(entry["recorded_at"]) is not int or entry["recorded_at"] < 1
                            or not isinstance(entry["reasons"], list)
                            or any(not isinstance(reason, str) for reason in entry["reasons"])
                        ):
                            raise ValueError("invalid memory record")
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"invalid failure-memory record on line {line_number}") from exc
                    self.entries[key] = entry
                    self.revision = max(self.revision, entry["recorded_at"])
            while len(self.entries) > capacity:
                weakest = min(self.entries, key=lambda k: (self.entries[k]["frequency"], self.entries[k]["recorded_at"]))
                del self.entries[weakest]

    def remember(self, plan: dict, reasons: list[str]) -> None:
        key = control_key(plan)
        self.revision += 1
        count = self.entries.get(key, {}).get("frequency", 0)
        self.entries[key] = {"reasons": list(reasons), "frequency": count + 1, "recorded_at": self.revision}
        if len(self.entries) > self.capacity:
            weakest = min(self.entries, key=lambda k: (self.entries[k]["frequency"], self.entries[k]["recorded_at"]))
            del self.entries[weakest]
        self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=".memory-", dir=self.path.parent, text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                for key, value in sorted(self.entries.items(), key=lambda pair: pair[1]["recorded_at"]):
                    output.write(json.dumps({
                        "language": key[0],
                        "timbre": key[1],
                        "vad": key[2],
                        **value,
                    }, ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(temporary_name, self.path)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    def retrieve(self, plan: dict) -> list[dict]:
        language, timbre, vad = control_key(plan)
        matches = [
            (key, value) for key, value in self.entries.items() if key[:2] == (language, timbre)
        ]
        matches.sort(key=lambda pair: (dist(vad, pair[0][2]), -pair[1]["frequency"], -pair[1]["recorded_at"]))
        return [
            {"vad": list(key[2]), "reasons": list(value["reasons"]), "frequency": value["frequency"]}
            for key, value in matches[:self.top_k]
        ]


def calibrate(
    plan: dict,
    *,
    spec_judge: Callable[[dict], dict],
    render: Callable[[str, dict], str],
    audio_judge: Callable[[dict, str, int], dict],
    policy: dict,
    revise: Callable[[dict, dict], dict] | None = None,
    memory: FailureMemory | None = None,
) -> dict:
    """Return a selected waveform reference and an audit trail for one construction query.

    Each invocation of the audio judge receives the intended plan and an opaque
    audio reference. Each renderer invocation must return a distinct reference
    whose waveform remains readable after later render calls.
    """
    loop = policy["loop"]
    retries = loop["fixed_plan_retries"]
    revisions = loop["plan_revisions"]
    audio_repeats = loop["audio_repeats"]
    if any(type(n) is not int or n < 0 for n in (retries, revisions)) or type(audio_repeats) is not int or audio_repeats < 1:
        raise ValueError("loop budgets must be non-negative integers and audio_repeats must be positive")
    qid, language = plan.get("qid"), plan.get("language")
    if not isinstance(qid, str) or not qid.strip() or language not in ("en", "zh"):
        raise ValueError("a construction plan requires qid and language")
    plan = deepcopy(plan)
    attempts: list[dict[str, Any]] = []
    rendered_refs: set[str] = set()
    persistent_failure = None

    def render_and_score(path: str, revision: int, stage: str) -> dict:
        audio_ref = render(path, deepcopy(plan))
        if not isinstance(audio_ref, str) or not audio_ref.strip():
            raise ValueError(f"renderer for {path} must return an audio reference")
        if audio_ref in rendered_refs:
            raise ValueError(f"renderer reused audio reference {audio_ref!r}")
        rendered_refs.add(audio_ref)
        replicate_decisions = []
        for replicate in range(1, audio_repeats + 1):
            scores = audio_judge(deepcopy(plan), audio_ref, replicate)
            replicate_decisions.append(score_audio(scores, policy["audio"]))
        score = sum(decision["score"] for decision in replicate_decisions) / audio_repeats
        dimensions = {
            field: sum(decision["dimensions"][field] for decision in replicate_decisions) / audio_repeats
            for field in replicate_decisions[0]["dimensions"]
        }
        reasons = list(dict.fromkeys(
            reason for decision in replicate_decisions for reason in decision["reasons"]
        ))
        candidate = {
            "path": path,
            "audio_ref": audio_ref,
            "accepted": all(decision["accepted"] for decision in replicate_decisions),
            "score": score,
            "reasons": reasons,
            "dimensions": dimensions,
            "replicates": replicate_decisions,
        }
        attempts.append({"stage": stage, "revision": revision, **candidate})
        return candidate

    for revision in range(revisions + 1):
        locally_valid = not validate_plan(plan)
        spec_scores = spec_judge(deepcopy(plan)) if locally_valid else None
        spec = check_spec(plan, spec_scores, policy["spec"])
        attempts.append({"stage": "spec", "revision": revision, **spec})
        feedback = {"spec": spec, "audio": [], "memory": []}
        if spec["accepted"]:
            candidates = [render_and_score(path, revision, "render") for path in PATHS]
            finest = max(candidates, key=lambda c: (c["accepted"], c["score"]))
            if not finest["accepted"]:
                for _ in range(retries):
                    candidate = render_and_score(finest["path"], revision, "resample")
                    candidates.append(candidate)
                    if candidate["accepted"]:
                        finest = candidate
                        break
            if finest["accepted"]:
                return {"qid": qid, "accepted": True, "plan": plan, "selected": finest, "attempts": attempts}
            feedback["audio"] = candidates
            reasons = list(dict.fromkeys(reason for item in candidates for reason in item["reasons"]))
            persistent_failure = (deepcopy(plan), reasons)
        elif locally_valid:
            persistent_failure = (deepcopy(plan), list(spec["reasons"]))

        if revision < revisions and revise is not None:
            if memory is not None and locally_valid:
                feedback["memory"] = memory.retrieve(plan)
            updated = revise(deepcopy(plan), deepcopy(feedback))
            base_fields = ("qid", "language", "query_type", "visible_query")
            if not isinstance(updated, dict) or any(updated.get(key) != plan.get(key) for key in base_fields):
                raise ValueError("plan revision must preserve qid, language, query_type and visible_query")
            plan = deepcopy(updated)
        else:
            break

    if memory is not None and persistent_failure is not None:
        remembered_plan, reasons = persistent_failure
        memory.remember(remembered_plan, reasons)
    return {"qid": qid, "accepted": False, "plan": plan, "selected": None, "attempts": attempts}
