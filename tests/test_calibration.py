from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from itertools import count
from pathlib import Path

from echoloc_pipeline.calibration import FailureMemory, calibrate
from echoloc_pipeline.construct import construct_query, propose_queries


def accepted_policy() -> dict:
    return {
        "spec": {
            "scale": [0, 1],
            "weights": {key: 0.25 for key in ("schema", "coverage", "context", "legal_control")},
            "threshold": 0.75,
        },
        "audio": {
            "scale": [0, 1],
            "weights": {
                "affect": 0.4, "intensity": 0.15, "transition": 0.15,
                "identity": 0.1, "content": 0.1, "naturalness": 0.1,
            },
            "threshold": 0.72,
            "hard_minima": {"identity": 0.5, "content": 0.8, "naturalness": 0.5},
        },
        "loop": {
            "fixed_plan_retries": 3,
            "plan_revisions": 1,
            "audio_repeats": 3,
            "failure_memory_capacity": 4,
            "failure_memory_top_k": 2,
        },
    }


def plan() -> dict:
    return {
        "qid": "query-001",
        "language": "en",
        "query_type": "dialogue",
        "visible_query": {"text": "I lost my keys."},
        "audio_content": "Let's take it one step at a time.",
        "final_generated_control": {
            "Global": {
                "Gender": "Female",
                "Age": "Young_Adult",
                "instruct_en": "Calm and steady.",
                "Persona": "Warm alto.",
            },
            "Control": [{
                "emotion": "calm",
                "level": "Level_2_Mild",
                "instruct_en": "Use a calm, even delivery.",
                "vad_coordinates": [0.4, 0.4, 0.5],
                "intensity": 0.4,
                "sample_text": "Let's take it one step at a time.",
            }],
        },
    }


def high_scores() -> dict:
    return {
        "affect": 0.9,
        "intensity": 0.9,
        "transition": 0.9,
        "identity": 0.9,
        "content": 0.9,
        "naturalness": 0.9,
        "hard_failures": [],
    }


class CalibrationTest(unittest.TestCase):
    def test_proposed_queries_keep_provenance_and_omit_source_excerpt(self) -> None:
        passage = {
            "passage_id": "passage-01",
            "source_id": "source-01",
            "source_group": "scene-01",
            "source_sha256": "a" * 64,
            "self_authored": True,
            "text": "An invented scene about misplaced keys.",
        }
        response = {
            "items": [
                {"query_type": "dialogue", "visible_query_text": "I lost my keys.",
                 "response_goal": "Respond calmly.", "query_voice": {"emotion": "worried"}},
                {"query_type": "instruction", "visible_query_text": "Say: 'I found them!'",
                 "response_goal": "Read the quoted line.", "query_voice": {"emotion": "neutral"}},
            ],
        }
        rows = propose_queries(passage, "en", lambda _: response)
        self.assertEqual(len({row["qid"] for row in rows}), 2)
        self.assertEqual({row["source"]["passage_id"] for row in rows}, {"passage-01"})
        self.assertTrue(all(row["source"]["self_authored"] for row in rows))
        self.assertNotIn(passage["text"], json.dumps(rows))
        self.assertEqual(rows, propose_queries(passage, "en", lambda _: response))

    def test_accepts_first_candidate_and_records_three_independent_judgments(self) -> None:
        judgment_log = []
        result = calibrate(
            plan(),
            spec_judge=lambda _: {
                "schema": 1, "coverage": 1, "context": 1, "legal_control": 1,
            },
            render=lambda path, _: f"local/{path}.wav",
            audio_judge=lambda _, audio, repeat: judgment_log.append((audio, repeat)) or high_scores(),
            policy=accepted_policy(),
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["selected"]["path"], "custom")
        self.assertEqual(judgment_log, [(f"local/{'custom' if i < 3 else 'design'}.wav", (i % 3) + 1) for i in range(6)])
        self.assertEqual(sum(row["stage"] == "spec" for row in result["attempts"]), 1)

    def test_validation_failure_does_not_call_spec_audio_or_render_services(self) -> None:
        invalid = plan()
        invalid["final_generated_control"]["Control"][0]["sample_text"] = "wrong text"
        result = calibrate(
            invalid,
            spec_judge=lambda _: self.fail("invalid plan should not reach judge"),
            render=lambda *_: self.fail("invalid plan should not render"),
            audio_judge=lambda *_: self.fail("invalid plan should not reach audio judge"),
            policy=accepted_policy(),
        )
        self.assertFalse(result["accepted"])
        self.assertIn("spans_do_not_cover_response_transcript", result["attempts"][0]["reasons"])

    def test_plan_revision_renders_both_paths_and_does_not_store_recovered_failure(self) -> None:
        calls = []
        memory = FailureMemory()
        policy = accepted_policy()
        policy["loop"]["fixed_plan_retries"] = 1

        def render(path, current):
            emotion = current["final_generated_control"]["Control"][0]["emotion"]
            calls.append((path, emotion))
            return f"{path}/{len(calls)}:{emotion}"

        def revise(current, feedback):
            self.assertEqual(len(feedback["audio"]), 3)
            current["final_generated_control"]["Control"][0]["emotion"] = "reassuring"
            return current

        result = calibrate(
            plan(),
            spec_judge=lambda _: dict.fromkeys(("schema", "coverage", "context", "legal_control"), 1),
            render=render,
            audio_judge=lambda _, ref, _repeat: (
                high_scores() if ref.endswith(":reassuring") else {**high_scores(), "affect": 0.2}
            ),
            revise=revise,
            memory=memory,
            policy=policy,
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(calls[-2:], [("custom", "reassuring"), ("design", "reassuring")])
        self.assertFalse(memory.entries)

    def test_persistent_audio_failure_is_stored_without_transcript_or_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            memory_path = Path(directory) / "memory.jsonl"
            memory = FailureMemory(capacity=3, top_k=2, path=memory_path)
            low = {**high_scores(), "content": 0.2}
            draws = count(1)
            result = calibrate(
                plan(),
                spec_judge=lambda _: {
                    "schema": 1, "coverage": 1, "context": 1, "legal_control": 1,
                },
                render=lambda path, _: f"private/location/{path}-{next(draws)}.wav",
                audio_judge=lambda *_: low,
                policy=accepted_policy(),
                revise=lambda old, _: old,
                memory=memory,
            )
            self.assertFalse(result["accepted"])
            self.assertEqual(sum(a["stage"] == "resample" for a in result["attempts"]), 3)
            self.assertEqual(sum(a["stage"] == "render" for a in result["attempts"]), 4)
            row = json.loads(memory_path.read_text(encoding="utf-8"))
            self.assertIn("content_below_hard_minimum", row["reasons"])
            self.assertNotIn("audio_ref", row)
            self.assertNotIn("Let's take it one step", memory_path.read_text(encoding="utf-8"))
            reloaded = FailureMemory(capacity=3, top_k=2, path=memory_path)
            self.assertEqual(reloaded.retrieve(plan())[0]["frequency"], 1)

    def test_construct_does_not_send_hidden_context_or_source_text_to_planner(self) -> None:
        requests = []
        candidate = {
            "qid": "query-001",
            "language": "en",
            "query_type": "dialogue",
            "visible_query": {"text": "I lost my keys."},
            "target_contract": {"response_goal": "Calm and supportive."},
            "hidden_context": {"scene_summary": "fictional hidden scene"},
            "source_event": "private source event",
            "source": {
                "source_id": "invented-scene",
                "source_group": "invented-source",
                "source_sha256": "a" * 64,
                "self_authored": True,
                "text": "Source excerpt stays in the source file.",
            },
        }
        planned = deepcopy(plan())
        planned["response_text"] = planned.pop("audio_content")
        planned["response_generated_control"] = planned.pop("final_generated_control")
        response = construct_query(
            candidate,
            planner=lambda messages: requests.append(messages) or planned,
            spec_judge=lambda _: {
                "schema": 1, "coverage": 1, "context": 1, "legal_control": 1,
            },
            render=lambda path, _: f"public/{path}.wav",
            audio_judge=lambda *_: high_scores(),
            policy=accepted_policy(),
        )
        prompt = json.dumps(requests[0], ensure_ascii=False)
        self.assertNotIn("fictional hidden scene", prompt)
        self.assertNotIn("private source event", prompt)
        self.assertNotIn("invented-scene", prompt)
        self.assertTrue(response["accepted"])
        self.assertEqual(response["qid"], "query-001")
        self.assertEqual(response["plan"]["source"]["source_id"], "invented-scene")
        self.assertTrue(response["plan"]["source"]["self_authored"])
        self.assertNotIn("text", response["plan"]["source"])

    def test_rejects_reused_audio_reference(self) -> None:
        with self.assertRaisesRegex(ValueError, "reused audio reference"):
            calibrate(
                plan(),
                spec_judge=lambda _: dict.fromkeys(("schema", "coverage", "context", "legal_control"), 1),
                render=lambda *_: "shared.wav",
                audio_judge=lambda *_: high_scores(),
                policy=accepted_policy(),
            )

    def test_terminal_spec_rejection_does_not_update_failure_memory(self) -> None:
        memory = FailureMemory(capacity=5, top_k=2)
        invalid = plan()
        result = calibrate(
            invalid,
            spec_judge=lambda _: {
                "schema": 1, "coverage": 1, "context": 0, "legal_control": 1,
            },
            render=lambda *_: self.fail("rejected plan should not render"),
            audio_judge=lambda *_: self.fail("rejected plan should not reach the audio judge"),
            policy={
                **accepted_policy(),
                "spec": {**accepted_policy()["spec"], "threshold": 0.9},
            },
            memory=memory,
        )
        self.assertFalse(result["accepted"])
        self.assertFalse(memory.entries)


if __name__ == "__main__":
    unittest.main()
