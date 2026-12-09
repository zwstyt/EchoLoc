from __future__ import annotations

import argparse
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from . import filter_queries, prepare_sft, serialize_controls
from .manifests import ManifestError, indexed_rows, read_allowlist


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class OfflinePipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.allowlist = [
            {"qid": "fixture-en", "split": "train", "source_group": "station", "source_kind": "synthetic"},
            {"qid": "fixture-zh", "split": "val", "source_group": "rooftop", "source_kind": "synthetic"},
        ]
        self.audio = []
        for qid in ("fixture-en", "fixture-zh"):
            filename = f"{qid}.wav"
            with wave.open(str(self.assets / filename), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                writer.writeframes(b"\x00\x00" * 160)
            self.audio.append({"qid": qid, "query_audio_path": filename})
        self.response = [
            {"qid": "fixture-en", "language": "en", "visible_query": {"text": "The gate changed again."}},
            {"qid": "fixture-zh", "language": "zh", "visible_query": {"text": "能帮我读这句话吗？"}},
        ]
        self.target = [
            {
                "qid": "fixture-en",
                "language": "en",
                "query_type": "dialogue",
                "combined": {"instruct": "Shift from calm to hopeful.", "txt": "Let's look.<EMO_CHANGE>There it is."},
            },
            {
                "qid": "fixture-zh",
                "language": "zh",
                "query_type": "instruction",
                "combined": {"instruct": "先平静后活泼。", "txt": "星星藏起来了。 <|EMO_CHANGE|> 月亮出来了。"},
            },
        ]

    def sft_args(self) -> argparse.Namespace:
        return argparse.Namespace(
            allowlist=write_rows(self.root / "allow.jsonl", self.allowlist),
            query_audio=write_rows(self.root / "audio.jsonl", self.audio),
            response_controls=write_rows(self.root / "response.jsonl", self.response),
            thinker_targets=write_rows(self.root / "target.jsonl", self.target),
            asset_root=self.assets,
            out_dir=self.root / "sft",
        )

    def test_join_and_sft_spacing(self) -> None:
        args = self.sft_args()
        self.assertFalse(args.out_dir.exists())
        prepare_sft.run(args)
        train = indexed_rows(args.out_dir / "train.jsonl")
        val = indexed_rows(args.out_dir / "val.jsonl")
        self.assertEqual(
            train["fixture-en"]["answer"],
            "Style: Shift from calm to hopeful.\n\nText: Let's look. <|EMO_CHANGE|> There it is.",
        )
        self.assertEqual(
            val["fixture-zh"]["answer"],
            "Style: 先平静后活泼。\n\nText: 星星藏起来了。<|EMO_CHANGE|>月亮出来了。",
        )
        self.assertEqual(train["fixture-en"]["audio_url"], "fixture-en.wav")
        self.assertEqual(train["fixture-en"]["oracle_response_text"], "Let's look. There it is.")
        self.assertEqual(
            json.loads((args.out_dir / "manifest.json").read_text())["counts"], {"train": 1, "val": 1}
        )
        with self.assertRaisesRegex(ManifestError, "already exists"):
            prepare_sft.run(args)

    def test_rejects_known_benchmark_provenance(self) -> None:
        self.response[0]["source_query_candidate"] = {"source": {"dataset": "VStyle"}}
        args = self.sft_args()
        with self.assertRaisesRegex(ManifestError, "VStyle marker"):
            prepare_sft.run(args)
        self.assertFalse(args.out_dir.exists())

    def test_rejects_target_drift_for_the_same_qid(self) -> None:
        self.target[0]["source_query"] = {"text": "A different query."}
        with self.assertRaisesRegex(ManifestError, "target query differs"):
            prepare_sft.run(self.sft_args())
        self.target[0]["source_query"] = self.response[0]["visible_query"]
        self.response[0]["audio_content"] = "An unrelated transcript."
        with self.assertRaisesRegex(ManifestError, "target text differs"):
            prepare_sft.run(self.sft_args())

    def test_serialization_fallback_preserves_source_fields(self) -> None:
        row = {
            "qid": "demo",
            "language": "en",
            "query_type": "dialogue",
            "response_text": "The answer.",
            "source": {"source_id": "invented", "self_authored": True, "text": "Source excerpt."},
            "final_generated_control": {
                "Global": {"instruct_en": 42, "instruct_zh": "平静。"},
                "Control": [{"instruct_en": 0, "instruct_zh": "语速平缓。", "sample_text": "The answer."}],
            },
        }
        result = serialize_controls.serialize(row)
        self.assertEqual(result["combined"], {"instruct": "平静。 语速平缓。", "txt": "The answer."})
        self.assertEqual(result["source"], {"source_id": "invented", "self_authored": True})
        self.assertNotIn("paper_plan", result)

    def test_transition_markers_follow_adjacent_canonical_labels(self) -> None:
        row = {
            "qid": "three-spans",
            "language": "en",
            "response_text": "First. Second. Third.",
            "final_generated_control": {
                "Global": {"instruct_en": "Speak softly."},
                "Control": [
                    {"instruct_en": "Quietly.", "emotion": "Calm", "level": "Level_1_Subtle",
                     "vad_coordinates": [0.2, 0.2, 0.2], "intensity": 0.2, "sample_text": "First. "},
                    {"instruct_en": "Firmly.", "emotion": "平静", "level": "Level_3_Strong",
                     "vad_coordinates": [0.7, 0.8, 0.7], "intensity": 0.8, "sample_text": "Second. "},
                    {"instruct_en": "With a smile.", "emotion": "happy", "level": "Level_3_Strong",
                     "vad_coordinates": [0.7, 0.8, 0.7], "intensity": 0.8, "sample_text": "Third."},
                ],
            },
        }
        result = serialize_controls.serialize(row)
        self.assertEqual(result["combined"]["txt"], "First. Second. <|EMO_CHANGE|> Third.")
        structured = result["paper_plan"]
        self.assertEqual(structured["text"], row["response_text"])
        self.assertEqual([span["emotion"] for span in structured["spans"]], ["calm", "calm", "happy"])
        self.assertEqual([span.get("transition", 0) for span in structured["spans"]], [0, 1, 0])
        self.assertEqual(structured["spans"][1]["intensity"], 0.8)
        formatted = serialize_controls.format_paper_plan(structured).splitlines()
        self.assertEqual(formatted[1], "<TEXT> First. Second. Third.")
        self.assertEqual(formatted[3], '<SPAN id=2 text="Second. " emotion=calm VAD=(0.7,0.8,0.7) intensity=0.8>')
        self.assertEqual(formatted[4], "<|EMO_CHANGE|>")
        controls = row["final_generated_control"]["Control"]
        controls[2]["emotion"] = "calm"
        result = serialize_controls.serialize(row)
        self.assertEqual(result["combined"]["txt"], row["response_text"])
        self.assertFalse(result["need_emochange"])

    def test_paper_sft_requires_approved_structured_spans_and_checks_style(self) -> None:
        for rows in (self.allowlist, self.audio, self.response, self.target):
            del rows[1:]
        response = self.response[0]
        response["audio_content"] = "Here it is."
        response["query_type"] = "dialogue"
        span = {
            "sample_text": "Here it is.", "emotion": "happy", "vad_coordinates": [0.8, 0.5, 0.6],
            "instruct_en": "Speak brightly.",
        }
        response["final_generated_control"] = {
            "Global": {"instruct_en": "Speak clearly."}, "Control": [span],
        }
        self.target[0] = serialize_controls.serialize(response)
        args = self.sft_args()
        args.target_format = "paper"
        with self.assertRaisesRegex(ManifestError, "paper target requires"):
            prepare_sft.run(args)
        span["intensity"] = 0.6
        self.target[0] = serialize_controls.serialize(response)
        self.target[0]["combined"]["instruct"] = "Speak angrily."
        args = self.sft_args()
        args.target_format = "paper"
        with self.assertRaisesRegex(ManifestError, "target style differs"):
            prepare_sft.run(args)
        self.target[0] = serialize_controls.serialize(response)
        args = self.sft_args()
        args.target_format = "paper"
        prepare_sft.run(args)
        answer = indexed_rows(args.out_dir / "train.jsonl")["fixture-en"]["answer"]
        self.assertTrue(answer.startswith("<STYLE> Speak clearly. Speak brightly.\n<TEXT> Here it is.\n"))
        self.assertTrue(answer.endswith('emotion=happy VAD=(0.8,0.5,0.6) intensity=0.6>'))

    def test_sft_requires_opt_in_for_fixture_scores(self) -> None:
        self.target[0]["fixture_scores"] = True
        args = self.sft_args()
        with self.assertRaisesRegex(ManifestError, "requires --allow-fixtures"):
            prepare_sft.run(args)
        self.assertFalse(args.out_dir.exists())
        args.allow_fixtures = True
        prepare_sft.run(args)
        row = indexed_rows(args.out_dir / "train.jsonl")["fixture-en"]
        self.assertIs(row["fixture_scores"], True)
        self.assertIs(json.loads((args.out_dir / "manifest.json").read_text())["fixture_scores"], True)

    def test_requires_complete_approved_qid_set(self) -> None:
        self.audio[0]["qid"] = "unknown"
        args = self.sft_args()
        with self.assertRaisesRegex(ManifestError, "unapproved qid"):
            prepare_sft.run(args)
        del self.audio[0]
        args = self.sft_args()
        with self.assertRaisesRegex(ManifestError, "missing approved qid"):
            prepare_sft.run(args)

    def test_rejects_duplicate_qid(self) -> None:
        self.audio.append(self.audio[0])
        with self.assertRaisesRegex(ManifestError, "duplicate qid"):
            prepare_sft.run(self.sft_args())

    def test_rejects_cross_split_groups_and_audio(self) -> None:
        self.allowlist[1]["source_group"] = self.allowlist[0]["source_group"]
        path = self.sft_args().allowlist
        with self.assertRaisesRegex(ManifestError, "spans train and val"):
            read_allowlist(path)
        self.allowlist[1]["source_group"] = "garden"
        self.audio[1]["query_audio_path"] = self.audio[0]["query_audio_path"]
        with self.assertRaisesRegex(ManifestError, "same audio file"):
            prepare_sft.run(self.sft_args())

    def test_rejects_path_outside_asset_root(self) -> None:
        (self.root / "elsewhere.wav").touch()
        self.audio[0]["query_audio_path"] = "../elsewhere.wav"
        with self.assertRaisesRegex(ManifestError, "asset-root-relative"):
            prepare_sft.run(self.sft_args())
        outside_link = self.assets / "elsewhere.wav"
        outside_link.symlink_to(self.root / "elsewhere.wav")
        self.audio[0]["query_audio_path"] = "elsewhere.wav"
        with self.assertRaisesRegex(ManifestError, "outside --asset-root"):
            prepare_sft.run(self.sft_args())

    def test_query_quality_gate_preserves_hard_fail(self) -> None:
        candidates = [
            {**response, "query_type": target["query_type"]}
            for response, target in zip(self.response, self.target)
        ]
        passed = {
            "qid": "fixture-en",
            "status": "scored",
            "hard_fail": False,
            "accept_level": "accept",
            "scores": {key: 4 for key in filter_queries.SCORE_FIELDS},
        }
        rejected = {**passed, "qid": "fixture-zh", "hard_fail": True}
        args = argparse.Namespace(
            allowlist=write_rows(self.root / "allow.jsonl", self.allowlist),
            candidates=write_rows(self.root / "candidates.jsonl", candidates),
            judgments=write_rows(self.root / "judgments.jsonl", [passed, rejected]),
            out_dir=self.root / "quality",
        )
        filter_queries.run(args)
        self.assertEqual(list(indexed_rows(args.out_dir / "accepted_queries.jsonl")), ["fixture-en"])
        self.assertEqual(indexed_rows(args.out_dir / "decisions.jsonl")["fixture-zh"]["reason"], "hard_fail")
        self.assertEqual(filter_queries.rejection_reason(None), "missing_judgment")
        invalid = {**passed, "scores": {**passed["scores"], "safety": "5"}}
        self.assertEqual(filter_queries.rejection_reason(invalid), "invalid_scores")


if __name__ == "__main__":
    unittest.main()
