from __future__ import annotations

import json
import unittest

from echoloc_pipeline.prompts import audio_judge_prompt, response_plan_prompt, spec_judge_prompt


class PromptTest(unittest.TestCase):
    def test_planner_prompt_carries_only_visible_contract(self) -> None:
        candidate = {
            "qid": "query-001",
            "language": "en",
            "query_type": "dialogue",
            "visible_query": {"text": "I lost my keys."},
            "target_contract": {"response_goal": "Calm and supportive."},
            "hidden_context": {"secret": "do not include"},
        }
        prompt = str(response_plan_prompt(candidate))
        self.assertIn("I lost my keys.", prompt)
        self.assertNotIn("do not include", prompt)

    def test_spec_scores_in_allowed_dimensions(self) -> None:
        prompt = str(spec_judge_prompt({"language": "en", "qid": "query-001"}))
        for dimension in ("schema", "coverage", "context", "legal_control"):
            self.assertIn(dimension, prompt)

    def test_audio_judge_is_blinded_to_candidate_path_and_accepts_replicate(self) -> None:
        row = {
            "language": "en",
            "visible_query": {"text": "Say this gently."},
            "audio_content": "Let's take it one step at a time.",
            "final_generated_control": {"Global": {}, "Control": []},
            "render_path": "best.wav",
        }
        messages = audio_judge_prompt(row, 2)
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["visible_query"], "Say this gently.")
        self.assertEqual(payload["response_text"], "Let's take it one step at a time.")
        self.assertEqual(payload["independent_call"], 2)
        prompt = json.dumps(messages)
        self.assertNotIn("best.wav", prompt)


if __name__ == "__main__":
    unittest.main()
