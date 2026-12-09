import unittest

from echoloc_pipeline.critics import AUDIO_DIMENSIONS, SPEC_DIMENSIONS, check_spec, score_audio, validate_plan


def plan():
    shared = {
        "emotion": "reassurance",
        "level": "Level_1_Subtle",
        "vad_coordinates": [0.6, 0.3, 0.5],
        "instruct_en": "Speak with gentle reassurance.",
    }
    return {
        "query_type": "dialogue",
        "visible_query": {"text": "I had a difficult day."},
        "audio_content": "Take a breath. Tell me what happened.",
        "response_generated_control": {
            "Global": {"Gender": "Female", "Age": "Young_Adult", "instruct_en": "A calm young adult woman."},
            "Control": [
                {**shared, "sample_text": "Take a breath."},
                {**shared, "sample_text": " Tell me what happened.", "intensity": 0.2},
            ],
        },
    }


SPEC_POLICY = {"scale": [1, 5], "weights": dict.fromkeys(SPEC_DIMENSIONS, 0.25), "threshold": 0.75}
AUDIO_POLICY = {
    "scale": [0, 1],
    "weights": dict(zip(AUDIO_DIMENSIONS, (0.40, 0.15, 0.15, 0.10, 0.10, 0.10))),
    "threshold": 0.72,
    "hard_minima": {"identity": 0.60, "content": 0.65, "naturalness": 0.60},
}


class SpecCriticTests(unittest.TestCase):
    def test_span_coverage_preserves_space_at_boundaries(self):
        row = plan()
        self.assertEqual(validate_plan(row), [])
        row["response_generated_control"]["Control"][1]["sample_text"] = "Tell me what happened."
        decision = check_spec(row, None, SPEC_POLICY)
        self.assertIsNone(decision["score"])
        self.assertIn("spans_do_not_cover_response_transcript", decision["reasons"])

    def test_instruction_transcript_uses_only_quoted_target(self):
        row = plan()
        row["query_type"] = "instruction"
        row["visible_query"]["text"] = 'In an encouraging voice, say: "Take a breath. Tell me what happened."'
        self.assertEqual(validate_plan(row), [])
        row["visible_query"]["text"] = 'In an encouraging voice, say: "Try again."'
        self.assertIn("instruction_response_differs_from_quoted_target", validate_plan(row))

    def test_vad_and_intensity_reject_non_finite_values_and_booleans(self):
        row = plan()
        span = row["response_generated_control"]["Control"][1]
        span["vad_coordinates"] = [0.3, True, 0.5]
        span["intensity"] = float("nan")
        self.assertIn("Control_1_invalid_vad", validate_plan(row))
        self.assertIn("Control_1_invalid_intensity", validate_plan(row))

    def test_schema_and_coverage_are_hard_checks_on_normalized_scores(self):
        raw = {**dict.fromkeys(SPEC_DIMENSIONS, 5), "coverage": 4}
        decision = check_spec(plan(), raw, SPEC_POLICY)
        self.assertFalse(decision["accepted"])
        self.assertAlmostEqual(decision["score"], 0.9375)
        self.assertEqual(decision["dimensions"]["coverage"], 0.75)
        self.assertEqual(decision["reasons"], ["coverage_below_required_1"])
        raw["coverage"] = 5
        self.assertTrue(check_spec(plan(), raw, SPEC_POLICY)["accepted"])


class AudioCriticTests(unittest.TestCase):
    def test_threshold_equality_is_accepted(self):
        raw = {**dict.fromkeys(AUDIO_DIMENSIONS, 0.72), "hard_failures": []}
        self.assertTrue(score_audio(raw, AUDIO_POLICY)["accepted"])
        raw["transition"] = 0.71
        self.assertEqual(score_audio(raw, AUDIO_POLICY)["reasons"], ["audio_score_below_threshold"])

    def test_high_aggregate_never_overrides_hard_failures(self):
        raw = {
            **dict.fromkeys(AUDIO_DIMENSIONS, 1),
            "identity": 0.59,
            "hard_failures": ["intelligibility"],
            "diagnosis": "Abrupt voice change and unintelligible ending.",
        }
        decision = score_audio(raw, AUDIO_POLICY)
        self.assertAlmostEqual(decision["score"], 0.959)
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["reasons"], ["severe_intelligibility", "identity_below_hard_minimum"])
        self.assertEqual(decision["diagnosis"], raw["diagnosis"])

    def test_missing_flags_or_scores_and_out_of_scale_scores_fail_loudly(self):
        perfect = dict.fromkeys(AUDIO_DIMENSIONS, 1.0)
        with self.assertRaisesRegex(ValueError, "hard_failures"):
            score_audio(perfect, AUDIO_POLICY)
        raw = {**perfect, "hard_failures": []}
        del raw["transition"]
        with self.assertRaisesRegex(ValueError, "transition"):
            score_audio(raw, AUDIO_POLICY)
        raw["transition"] = 1.01
        with self.assertRaisesRegex(ValueError, "transition"):
            score_audio(raw, AUDIO_POLICY)

    def test_malformed_policies_fail_loudly(self):
        raw = {**dict.fromkeys(AUDIO_DIMENSIONS, 1.0), "hard_failures": []}
        policy = {**AUDIO_POLICY, "weights": dict.fromkeys(AUDIO_DIMENSIONS, 0.1)}
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            score_audio(raw, policy)
        policy = {**AUDIO_POLICY, "hard_minima": {"identity": 0.6}}
        with self.assertRaisesRegex(ValueError, "hard_minima"):
            score_audio(raw, policy)


if __name__ == "__main__":
    unittest.main()
