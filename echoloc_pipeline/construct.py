"""Join query planning to the Spec-Critic and Audio-Critic calibration loop."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from typing import Any

from data_construction.manifests import SOURCE_FIELDS, check_provenance, provenance_fields

from .calibration import FailureMemory, calibrate
from .prompts import query_candidate_prompt, response_plan_prompt


def propose_queries(
    passage: dict[str, Any],
    language: str,
    planner: Callable[[list[dict[str, str]]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create two proposed queries and bind them to the miner's provenance."""
    provenance = {name: passage[name] for name in SOURCE_FIELDS if name in passage}
    identifiers = ("passage_id", "source_id", "source_group", "source_sha256")
    if any(not isinstance(provenance.get(name), str) or not provenance[name].strip() for name in identifiers):
        raise ValueError("passage provenance is incomplete")
    check_provenance(provenance, "passage")
    text = passage.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("passage.text is required")
    result = planner(query_candidate_prompt(text, language))
    items = result.get("items") if isinstance(result, dict) else None
    if not isinstance(items, list) or len(items) != 2 or any(not isinstance(item, dict) for item in items):
        raise ValueError("query planner must return exactly two items")
    rows = []
    for item in items:
        query_type = item.get("query_type")
        query_text = item.get("visible_query_text")
        response_goal = item.get("response_goal")
        voice = item.get("query_voice")
        if query_type not in ("dialogue", "instruction") or not isinstance(voice, dict):
            raise ValueError("query plan needs a supported query_type and query_voice")
        if any(not isinstance(field, str) or not field.strip() for field in (query_text, response_goal)):
            raise ValueError("query plan needs text and a response goal")
        identifier = "\0".join((provenance["passage_id"], language, query_type, query_text.strip()))
        rows.append({
            "qid": "query-" + sha256(identifier.encode("utf-8")).hexdigest()[:20],
            "query_type": query_type,
            "language": language,
            "visible_query": {"text": query_text.strip()},
            "query_voice": voice,
            "target_contract": {"response_goal": response_goal.strip()},
            "source": provenance,
            "source_group": provenance["source_group"],
        })
    if {row["query_type"] for row in rows} != {"dialogue", "instruction"}:
        raise ValueError("query planner must return one dialogue and one instruction")
    return rows


def construct_query(
    candidate: dict[str, Any],
    *,
    planner: Callable[[list[dict[str, str]]], dict[str, Any]],
    spec_judge: Callable[[dict], dict],
    render: Callable[[str, dict], str],
    audio_judge: Callable[[dict, str, int], dict],
    policy: dict,
    revise: Callable[[dict, dict], dict] | None = None,
    memory: FailureMemory | None = None,
) -> dict:
    """Construct one accepted training tuple or return it as rejected.

    The planning request receives the visible query, user voice target and
    response contract. It never receives source passages or hidden context.
    Service calls, TTS paths and API credentials remain under caller control.
    """
    qid, language, query_type = candidate.get("qid"), candidate.get("language"), candidate.get("query_type")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("candidate.qid is required")
    check_provenance(candidate, qid)
    if language not in ("en", "zh") or query_type not in ("dialogue", "instruction"):
        raise ValueError("candidate needs a supported language and query_type")
    visible = candidate.get("visible_query")
    if not isinstance(visible, dict) or not isinstance(visible.get("text"), str) or not visible["text"].strip():
        raise ValueError("candidate.visible_query.text is required")
    target_contract = candidate.get("target_contract")
    response_goal = target_contract.get("response_goal") if isinstance(target_contract, dict) else None
    if not isinstance(response_goal, str) or not response_goal.strip():
        raise ValueError("candidate.target_contract.response_goal is required")

    visible = {"text": visible["text"]}
    planner_input = {
        "qid": qid,
        "language": language,
        "query_type": query_type,
        "visible_query": deepcopy(visible),
        "query_voice": deepcopy(candidate.get("query_voice")),
        "target_contract": {"response_goal": response_goal},
    }
    plan = planner(response_plan_prompt(planner_input))
    if not isinstance(plan, dict):
        raise ValueError("planner must return a response-plan object")
    plan_fields = ("response_text", "audio_content", "response_generated_control", "final_generated_control")
    plan = {
        **{name: plan[name] for name in plan_fields if name in plan},
        **{name: planner_input[name] for name in ("qid", "language", "query_type", "visible_query")},
    }
    result = calibrate(
        plan,
        spec_judge=spec_judge,
        render=render,
        audio_judge=audio_judge,
        policy=policy,
        revise=revise,
        memory=memory,
    )
    result["plan"].update(provenance_fields(candidate))
    return result
