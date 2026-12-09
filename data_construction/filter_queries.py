from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Optional

from .manifests import ManifestError, Row, read_aligned_rows, read_allowlist, required_text, write_outputs


SCORE_FIELDS = {
    "conversational_realism",
    "semantic_sufficiency",
    "acoustic_observability",
    "emotion_value",
    "target_contract_fit",
    "safety",
    "diversity_value",
    "overall",
}


def rejection_reason(judgment: Optional[Row]) -> str:
    if judgment is None:
        return "missing_judgment"
    if judgment.get("status") != "scored":
        return "unscored"
    if judgment.get("hard_fail") is True:
        return "hard_fail"
    if judgment.get("hard_fail") is not False:
        return "invalid_hard_fail"
    if judgment.get("accept_level") != "accept":
        return "not_accepted"
    scores = judgment.get("scores")
    if (
        not isinstance(scores, dict)
        or scores.keys() != SCORE_FIELDS
        or any(type(score) is not int or not 1 <= score <= 5 for score in scores.values())
    ):
        return "invalid_scores"
    if 1 in scores.values() or min(scores["safety"], scores["overall"]) < 4:
        return "below_threshold"
    return ""


def run(args: argparse.Namespace) -> None:
    allowlist = read_allowlist(args.allowlist)
    candidates = read_aligned_rows(args.candidates, allowlist)
    judgments = read_aligned_rows(args.judgments, allowlist, complete=False)
    accepted = []
    decisions = []
    for qid, row in sorted(candidates.items()):
        query_type = required_text(row, "query_type", qid)
        language = required_text(row, "language", qid)
        if query_type not in {"dialogue", "instruction"} or language not in {"zh", "en"}:
            raise ManifestError(f"{qid}: unsupported query_type or language")
        visible = row.get("visible_query")
        if not isinstance(visible, dict):
            raise ManifestError(f"{qid}: expected visible_query object")
        query_text = required_text(visible, "text", qid)
        judgment = judgments.get(qid)
        if judgment is not None and judgment.get("query_type", query_type) != query_type:
            raise ManifestError(f"{qid}: query_type mismatch with judgment")
        reason = rejection_reason(judgment)
        decisions.append({"qid": qid, "accepted": not reason, "reason": reason or "accepted"})
        if not reason:
            accepted.append({
                "qid": qid,
                "language": language,
                "query_type": query_type,
                "visible_query": {"text": query_text},
                **{key: row[key] for key in ("source", "source_group", "query_voice", "target_contract") if key in row},
            })
    write_outputs(
        args.out_dir,
        {
            "accepted_queries.jsonl": accepted,
            "accepted_allowlist.jsonl": [allowlist[row["qid"]] for row in accepted],
            "decisions.jsonl": decisions,
        },
        {
            "policy": "construction_query_quality_v1",
            "counts_by_decision": dict(sorted(Counter(row["reason"] for row in decisions).items())),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply local construction-time query quality decisions.")
    for flag in ("allowlist", "candidates", "judgments", "out-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
