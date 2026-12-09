"""Replay hand-written plans with synthetic critic scores."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from data_construction.manifests import indexed_rows, write_outputs
from echoloc_pipeline.calibration import calibrate
from echoloc_pipeline.critics import AUDIO_DIMENSIONS, SPEC_DIMENSIONS
from echoloc_pipeline.policy import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    examples = Path(__file__).resolve().parent
    policy = load_policy(examples.parent / "echoloc_pipeline" / "policy.example.json")
    plans = indexed_rows(examples / "response_controls.jsonl")
    traces = []
    for qid, plan in plans.items():
        draws: Counter[str] = Counter()
        observations: dict[str, tuple[float, list[str]]] = {}

        def render(path: str, _: dict) -> str:
            draws[path] += 1
            ref = f"fixture:{qid}/{path}/{draws[path]}"
            if qid == "demo-transfer-001":
                score = {"design": 0.65, "custom": 0.69}[path] if draws[path] == 1 else 0.85
                flags = []
            else:
                score = {"design": 0.88, "custom": 0.92}[path]
                flags = ["content"] if path == "custom" else []
            observations[ref] = (score, flags)
            return ref

        def judge_audio(_: dict, ref: str, _repeat: int) -> dict:
            score, flags = observations[ref]
            return {**dict.fromkeys(AUDIO_DIMENSIONS, score), "hard_failures": flags}

        def judge_spec(_: dict) -> dict:
            scores = dict.fromkeys(SPEC_DIMENSIONS, 1)
            if qid == "demo-key-003":
                scores.update(context=0.0, legal_control=0.5)
                scores["diagnosis"] = "The reply does not address getting back inside."
            return scores

        result = calibrate(
            plan,
            spec_judge=judge_spec,
            render=render,
            audio_judge=judge_audio,
            policy=policy,
        )
        traces.append({**result, "fixture_scores": True})

    write_outputs(
        args.out_dir,
        {"decisions.jsonl": traces},
        {"fixture_scores": True, "accepted": sum(result["accepted"] for result in traces), "total": len(plans)},
    )
    for trace in traces:
        selected = trace["selected"]
        print(json.dumps({
            "qid": trace["qid"],
            "selected": selected["audio_ref"] if selected else None,
            "audio_attempts": sum(a["stage"] != "spec" for a in trace["attempts"]),
        }))


if __name__ == "__main__":
    main()
