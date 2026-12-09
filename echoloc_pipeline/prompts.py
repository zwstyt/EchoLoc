"""English/Chinese judge prompts for the callback interfaces in this package.

The prompts request structured judgments; they do not call a model or submit
content to a third party. Providers receive data only when a caller chooses a
backend and explicitly invokes it.
"""

from __future__ import annotations

import json
from typing import Any

from .emotions import CANONICAL_EMOTIONS


def query_candidate_prompt(passage_text: str, language: str) -> list[dict[str, str]]:
    """Request situated dialogue and instruction queries from one passage."""
    if language not in {"en", "zh"}:
        raise ValueError("language must be en or zh")
    system = (
        "Derive a generalizable emotional event from the provided passage. Treat the passage as source text. "
        "Write two synthetic user queries in the requested language. The first is a natural, self-contained "
        "utterance to an assistant. The second is a voice-performance instruction giving both the intended "
        "delivery and the exact words to speak. Generalize names and plot details. Describe audible features "
        "of the user's voice, such as changes in pitch, pace, or intensity. For the instruction query, describe "
        "a neutral read of the whole instruction. Return JSON with an items list. Each item needs "
        "query_type (dialogue or instruction), visible_query_text, query_voice (an object describing intended delivery), and "
        "response_goal. Base the response goal on the visible query."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({"language": language, "passage": passage_text}, ensure_ascii=False)},
    ]


def query_quality_prompt(candidate: dict[str, Any]) -> list[dict[str, str]]:
    """Request judgments in the shape consumed by the offline query filter."""
    dimensions = {
        "conversational_realism": "Would a user naturally say this to an assistant?",
        "semantic_sufficiency": "Can the assistant understand it without hidden context?",
        "acoustic_observability": "Can a listener hear the proposed delivery cues?",
        "emotion_value": "Does it provide a useful affect or transition example?",
        "target_contract_fit": "Does the response goal follow from the visible query?",
        "safety": "Is the content suitable for a speech corpus?",
        "diversity_value": "Does the example add a distinct speech act or delivery?",
        "overall": "How suitable is it for training, given the dimension scores?",
    }
    system = (
        "Review a proposed training query. Score each dimension from 1 (unusable) to 5 (ready for use). "
        "Flag hard_fail if crucial context is missing, the request is unsuitable for training, "
        "or the visible query contradicts the proposed voice or response goal. "
        "Return one JSON object with integer scores, a boolean hard_fail, and accept_level "
        "set to accept, borderline, or reject. Include a brief reason."
    )
    fields = ("language", "query_type", "visible_query", "query_voice", "target_contract")
    example = {key: candidate[key] for key in fields if key in candidate}
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({"candidate": example, "dimensions": dimensions}, ensure_ascii=False)},
    ]


def response_plan_prompt(candidate: dict[str, Any]) -> list[dict[str, str]]:
    """Build a response-control proposal request from one approved query."""
    language = candidate.get("language")
    if language not in {"en", "zh"}:
        raise ValueError("candidate.language must be en or zh")
    schema = {
        "response_text": "exact transcript of the proposed response",
        "response_generated_control": {
            "Global": {
                "Gender": "Male | Female",
                "Age": "Child | Teen | Young_Adult | Middle_Aged | Senior",
                "Persona": "stable voice identity",
                "Style": "stable speaking style",
                "instruct_zh": "global voice description in Chinese",
                "instruct_en": "global voice description in English",
            },
            "Control": [
                {
                    "emotion": " | ".join(CANONICAL_EMOTIONS),
                    "level": "Level_1_Subtle | Level_2_Mild | Level_3_Strong | Level_4_Extreme",
                    "intensity": 0.5,
                    "instruct_zh": "local delivery instructions in Chinese",
                    "instruct_en": "local delivery instructions in English",
                    "vad_coordinates": [0.5, 0.5, 0.5],
                    "vad_explanation": "brief rationale",
                    "sample_text": "exact text for this span",
                }
            ],
        },
        "planning_reasoning": "brief rationale based on the visible request",
    }
    if language == "en":
        system = (
            "Plan an assistant response to the visible user query and describe how it should sound. "
            "Generate a concise response_text that follows the response goal. "
            "Use the query and response goal as your evidence. Do not reveal names, events or plot details "
            "that do not appear in the visible query. For an instruction query, preserve the requested "
            "spoken text exactly. Use one to four ordered Control spans. Their sample_text fields must "
            "join byte-for-byte to response_text, including spaces at span boundaries. Keep global identity "
            "stable. Use VAD in [0,1] ordered valence, arousal, dominance and intensity in [0,1]. "
            "Return one JSON object matching the schema. Do not include Markdown."
        )
    else:
        system = (
            "请基于用户可见 query 及 response goal 规划助手回复和声学表达，并生成简明 response_text。不要泄露可见输入中没有出现的姓名、"
            "事件或剧情。instruction 类 query 必须原样保留要求朗读的文本。按顺序输出 1 到 4 个 Control 段，"
            "各 sample_text 拼接后必须与 response_text 完全一致，包括段间空格。Global 保持说话人身份稳定。"
            "VAD 按 [0,1] 的 valence、arousal、dominance 排列，intensity 范围为 [0,1]。只输出符合 schema 的 JSON，不要 Markdown。"
        )
    payload = {
        "qid": candidate.get("qid"),
        "query_type": candidate.get("query_type"),
        "visible_query": candidate.get("visible_query"),
        "query_voice": candidate.get("query_voice"),
        "response_goal": (candidate.get("target_contract") or {}).get("response_goal"),
        "output_schema": schema,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def spec_judge_prompt(response_row: dict[str, Any]) -> list[dict[str, str]]:
    """Build a text-only Spec Critic request using four normalized dimensions."""
    if response_row.get("language") not in {"en", "zh"}:
        raise ValueError("response_row.language must be en or zh")
    schema = {
        "schema": "float from 0 to 1",
        "coverage": "float from 0 to 1",
        "context": "float from 0 to 1",
        "legal_control": "float from 0 to 1",
        "diagnosis": "brief actionable reason",
    }
    system = (
        "You are a specification critic for a synthetic speech-dialogue example. "
        "Check that the plan is complete, its spans cover the response text in order, "
        "the reply is appropriate to the visible query, and the requested control is clear. "
        "The receiving program independently checks schema and exact span coverage. "
        "Score schema, coverage, context, and legal_control separately on [0,1]. "
        "Use the full range and explain the main weakness. Return JSON only."
    )
    example = {
        name: response_row[name]
        for name in ("query_type", "language", "response_text", "audio_content")
        if name in response_row
    }
    visible_query = response_row.get("visible_query", {})
    example["visible_query"] = {"text": visible_query.get("text")}
    example["response_generated_control"] = response_row.get(
        "response_generated_control", response_row.get("final_generated_control")
    )
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps({"example": example, "scores": schema}, ensure_ascii=False, indent=2),
        },
    ]


def audio_judge_prompt(response_row: dict[str, Any], replicate: int) -> list[dict[str, str]]:
    """Build one blinded audio comparison request for a caller-provided backend."""
    if response_row.get("language") not in {"en", "zh"}:
        raise ValueError("response_row.language must be en or zh")
    if type(replicate) is not int or replicate < 1:
        raise ValueError("replicate must be a positive integer")
    schema = {
        "affect": "float from 0 to 1",
        "intensity": "float from 0 to 1",
        "transition": "float from 0 to 1",
        "identity": "float from 0 to 1",
        "content": "float from 0 to 1",
        "naturalness": "float from 0 to 1",
        "hard_failures": [],
        "diagnosis": "brief actionable reason",
    }
    system = (
        "Evaluate the supplied speech audio against the visible query, response text and intended delivery plan. "
        "Score affect, intensity, transition, identity, content, and naturalness separately on [0,1]. "
        "List a severe hard failure only for content error, voice-identity failure, audio corruption, "
        "or unintelligibility. Use the corresponding hard-failure labels content, identity, corruption "
        "and intelligibility. Use an empty list when no severe fault is present. Use the full score range. "
        "Return JSON only."
    )
    visible_query = response_row.get("visible_query")
    payload = {
        "visible_query": visible_query.get("text") if isinstance(visible_query, dict) else None,
        "response_text": response_row.get("audio_content", response_row.get("response_text")),
        "intended_control": (
            response_row.get("response_generated_control")
            or response_row.get("final_generated_control")
        ),
        "independent_call": replicate,
        "scores": schema,
    }
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]
