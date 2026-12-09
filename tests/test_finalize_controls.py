from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_construction import filter_queries, finalize_controls
from data_construction.manifests import ManifestError, indexed_rows
from tests.test_calibration import plan


class FinalizeControlsTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.assignments = [
            {
                "qid": "query-001", "split": "train", "source_group": "station",
                "source_kind": "licensed_corpus", "source_ref": "fixture terms v1",
                "source": {"source_id": "station", "source_group": "station"},
            },
            {"qid": "query-002", "split": "val", "source_group": "garden", "source_kind": "self_authored"},
        ]
        self.plan = plan()
        self.plan["source"] = {"source_group": "station", "passage_id": "passage-1"}
        self.decisions = [
            {
                "qid": "query-001", "accepted": True, "plan": self.plan,
                "selected": {"accepted": True, "audio_ref": "response-1.wav"},
            },
            {"qid": "query-002", "accepted": False, "plan": {"qid": "query-002"}, "selected": None},
        ]
        self.audio = [{"qid": "query-001", "query_audio_path": "query-1.wav"}]

    def rows(self, name: str, records: list[dict]) -> Path:
        path = self.root / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        return path

    def finalize_args(self, name: str = "finalized") -> Namespace:
        return Namespace(
            allowlist=self.rows("approved", self.assignments),
            decisions=self.rows("decisions", self.decisions),
            query_audio=self.rows("audio", self.audio),
            out_dir=self.root / name,
        )

    def test_query_quality_writes_subset_of_original_allowlist(self) -> None:
        judgment = {
            "qid": "query-001", "status": "scored", "hard_fail": False, "accept_level": "accept",
            "scores": dict.fromkeys(filter_queries.SCORE_FIELDS, 4),
        }
        rejected = {**self.plan, "qid": "query-002", "source": {"source_group": "garden", "passage_id": "passage-2"}}
        args = Namespace(
            allowlist=self.rows("approved", self.assignments),
            candidates=self.rows("candidates", [self.plan, rejected]),
            judgments=self.rows("judgments", [judgment]),
            out_dir=self.root / "quality",
        )
        filter_queries.run(args)
        self.assertEqual(indexed_rows(args.out_dir / "accepted_allowlist.jsonl"), {"query-001": self.assignments[0]})
        self.assertEqual(indexed_rows(args.out_dir / "decisions.jsonl")["query-002"]["reason"], "missing_judgment")

    def test_filters_rejected_rows_and_preserves_accepted_provenance(self) -> None:
        for include_rejected_audio in (False, True):
            with self.subTest(include_rejected_audio=include_rejected_audio):
                if include_rejected_audio:
                    self.audio.append({"qid": "query-002"})
                args = self.finalize_args(f"finalized-{include_rejected_audio}")
                finalize_controls.run(args)
                self.assertEqual(indexed_rows(args.out_dir / "allowlist.jsonl"), {"query-001": self.assignments[0]})
                self.assertEqual(indexed_rows(args.out_dir / "query_audio.jsonl"), {"query-001": self.audio[0]})
                finalized = indexed_rows(args.out_dir / "response_controls.jsonl")
                self.assertEqual(list(finalized), ["query-001"])
                response = finalized["query-001"]
                self.assertEqual(response["response_audio_ref"], "response-1.wav")
                self.assertEqual(response["source"], {**self.assignments[0]["source"], **self.plan["source"]})
                self.assertEqual(response["source_ref"], "fixture terms v1")
                self.assertEqual(response["split"], "train")
                self.assertEqual(json.loads((args.out_dir / "manifest.json").read_text(encoding="utf-8")), {
                    "accepted": 1, "rejected": 1, "counts": {"train": 1, "val": 0},
                })

    def test_requires_decision_for_every_approved_query(self) -> None:
        self.decisions.pop()
        args = self.finalize_args()
        with self.assertRaisesRegex(ManifestError, "missing approved qid 'query-002'"):
            finalize_controls.run(args)
        self.assertFalse(args.out_dir.exists())

    def test_all_queries_can_fail_calibration(self) -> None:
        self.decisions[0] = {"qid": "query-001", "accepted": False, "plan": self.plan, "selected": None}
        self.audio.clear()
        args = self.finalize_args()
        finalize_controls.run(args)
        self.assertEqual(indexed_rows(args.out_dir / "allowlist.jsonl"), {})
        self.assertEqual(json.loads((args.out_dir / "manifest.json").read_text(encoding="utf-8")), {
            "accepted": 0, "rejected": 2, "counts": {"train": 0, "val": 0},
        })

    def test_fixture_reference_requires_opt_in_and_labels_export(self) -> None:
        self.decisions[0]["selected"]["audio_ref"] = "fixture:query-001/custom/1"
        args = self.finalize_args()
        with self.assertRaisesRegex(ManifestError, "requires --allow-fixtures"):
            finalize_controls.run(args)
        self.assertFalse(args.out_dir.exists())
        args.allow_fixtures = True
        finalize_controls.run(args)
        control = indexed_rows(args.out_dir / "response_controls.jsonl")["query-001"]
        self.assertIs(control["fixture_scores"], True)
        self.assertIs(json.loads((args.out_dir / "manifest.json").read_text())["fixture_scores"], True)

    def test_checks_accepted_plan_and_selected_render(self) -> None:
        decision = self.decisions[0]
        for invalid, message in (
            ({"plan": {**self.plan, "qid": "query-002"}}, "plan must have"),
            ({"plan": {**self.plan, "audio_content": "Wrong text"}}, "invalid accepted plan"),
            ({"plan": {**self.plan, "source_group": "garden"}}, "conflicting source_group"),
            ({"plan": {**self.plan, "source": {"source_id": "garden"}}}, r"conflicting source\.source_id"),
            ({"selected": {"accepted": True, "audio_ref": ""}}, "audio_ref"),
            ({"selected": {"accepted": False, "audio_ref": "test.wav"}}, "select an accepted render"),
        ):
            with self.subTest(invalid=invalid):
                self.decisions[0] = {**decision, **invalid}
                args = self.finalize_args()
                with self.assertRaisesRegex(ManifestError, message):
                    finalize_controls.run(args)
                self.assertFalse(args.out_dir.exists())

    def test_checks_query_audio_coverage_and_metadata(self) -> None:
        match = self.audio[0]
        for rows, message in (
            ([], "missing query audio"),
            ([match, {"qid": "unapproved"}], "unapproved qid"),
            ([{**match, "language": "zh"}], "conflicting language"),
            ([{**match, "visible_query": {"text": "Another query."}}], r"conflicting visible_query\.text"),
        ):
            with self.subTest(rows=rows):
                self.audio = rows
                args = self.finalize_args()
                with self.assertRaisesRegex(ManifestError, message):
                    finalize_controls.run(args)
                self.assertFalse(args.out_dir.exists())


if __name__ == "__main__":
    unittest.main()
