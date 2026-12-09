from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from echoloc_pipeline.mine_passages import ManifestError, mine_passages, salience_score


class MinePassagesTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)

    def write_manifest(self, row: dict) -> Path:
        manifest = self.root / "sources.jsonl"
        manifest.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        return manifest

    def test_emits_bounded_chapter_aware_passages_with_relative_provenance(self) -> None:
        source_path = self.root / "texts" / "invented_story.txt"
        source_path.parent.mkdir()
        line_one = "林岚沿着花园的小路慢慢走，晚风吹过树梢，远处的灯一盏盏亮了起来。" * 3
        line_two = "她停下脚步，看见朋友站在门边，脸上带着久别重逢的笑意。" * 3
        line_three = "两个人并肩走向湖边，谈起那些让他们重新振作的小事。" * 3
        source_path.write_text(
            f"Chapter 1: The garden\n{line_one}\n{line_two}\n第二章 湖边\n{line_three}\n",
            encoding="utf-8",
        )
        manifest = self.write_manifest(
            {
                "source_id": "story-01",
                "source_group": "garden-arc",
                "input_path": "texts/invented_story.txt",
                "self_authored": True,
            }
        )

        passages = mine_passages(manifest, max_chars=100, overlap_chars=12, max_passages=20)

        self.assertGreaterEqual(len(passages), 3)
        self.assertTrue(all(len(row["text"]) <= 100 for row in passages))
        self.assertEqual({row["source_id"] for row in passages}, {"story-01"})
        self.assertEqual({row["source_group"] for row in passages}, {"garden-arc"})
        self.assertEqual({row["input_path"] for row in passages}, {"texts/invented_story.txt"})
        self.assertTrue(all(row["self_authored"] is True for row in passages))
        self.assertEqual(
            {row["chapter"] for row in passages},
            {"Chapter 1: The garden", "第二章 湖边"},
        )
        self.assertTrue(all(row["line_span"][0] <= row["line_span"][1] for row in passages))
        repeated = mine_passages(manifest, max_chars=100, overlap_chars=12, max_passages=20)
        self.assertEqual([row["passage_id"] for row in passages], [row["passage_id"] for row in repeated])

    def test_salience_score_rewards_dialogue_and_affect_cues(self) -> None:
        plain = "他们沿着小路走了很久，天色渐渐暗下来。"
        expressive = "林岚：“我真的很害怕！”她颤抖着喊道，眼泪落了下来。"

        self.assertGreater(salience_score(expressive), salience_score(plain))

    def test_requires_rights_declaration(self) -> None:
        source_path = self.root / "story.txt"
        source_path.write_text("两位朋友在花园里交谈。", encoding="utf-8")
        manifest = self.write_manifest(
            {
                "source_id": "story-01",
                "source_group": "garden-arc",
                "input_path": "story.txt",
            }
        )

        with self.assertRaisesRegex(ManifestError, "self_authored=true or a nonempty rights_ref"):
            mine_passages(manifest, max_chars=100, overlap_chars=0, max_passages=5)

    def test_rejects_paths_outside_manifest_directory(self) -> None:
        outside_path = self.root.parent / f"{self.root.name}-outside.txt"
        self.addCleanup(outside_path.unlink, missing_ok=True)
        outside_path.write_text("原创测试文本。", encoding="utf-8")
        manifest = self.write_manifest(
            {
                "source_id": "story-01",
                "source_group": "garden-arc",
                "input_path": f"../{outside_path.name}",
                "self_authored": True,
            }
        )

        with self.assertRaisesRegex(ManifestError, "must stay relative"):
            mine_passages(manifest, max_chars=100, overlap_chars=0, max_passages=5)


if __name__ == "__main__":
    unittest.main()
