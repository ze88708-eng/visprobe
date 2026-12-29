"""Unit tests for visprobe.datasets.pope."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from visprobe.datasets.pope import EvalItem, load_manifest, manifest_summary


class TestEvalItem(unittest.TestCase):
    """Validate EvalItem construction and type/value guardrails."""

    def test_valid_eval_item(self) -> None:
        item = EvalItem(
            item_id="q1",
            source_id="img_001",
            image_path="images/img_001.jpg",
            question="Is there a dog in the image?",
            label=True,
        )
        self.assertEqual(item.item_id, "q1")
        self.assertEqual(item.source_id, "img_001")
        self.assertTrue(item.label)

    def test_rejects_empty_fields_and_non_bool_label(self) -> None:
        with self.assertRaises(ValueError):
            EvalItem("", "s1", "a.jpg", "Q?", True)
        with self.assertRaises(ValueError):
            EvalItem("q1", "   ", "a.jpg", "Q?", True)
        with self.assertRaises(ValueError):
            EvalItem("q1", "s1", "", "Q?", True)
        with self.assertRaises(ValueError):
            EvalItem("q1", "s1", "a.jpg", " ", True)
        with self.assertRaises(TypeError):
            EvalItem("q1", "s1", "a.jpg", "Q?", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EvalItem("q1", "s1", "a.jpg", "Q?", "yes")  # type: ignore[arg-type]


class TestLoadManifestAndSummary(unittest.TestCase):
    """Verify JSONL manifest loading, validation, deduplication, and summaries."""

    def _write_lines(self, tmpdir: str, lines: list[str]) -> Path:
        path = Path(tmpdir) / "manifest.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_load_valid_manifest_with_bool_and_yes_no_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_lines(
                tmpdir,
                [
                    json.dumps(
                        {
                            "item_id": "i1",
                            "source_id": "src_a",
                            "image_path": "a.jpg",
                            "question": "Is there a cat?",
                            "label": True,
                        }
                    ),
                    "",  # blank lines should be skipped cleanly
                    json.dumps(
                        {
                            "item_id": "i2",
                            "source_id": "src_a",
                            "image_path": "a.jpg",
                            "question": "Is there a car?",
                            "label": "no",
                        }
                    ),
                    json.dumps(
                        {
                            "item_id": "i3",
                            "source_id": "src_b",
                            "image_path": "b.jpg",
                            "question": "Is there a bus?",
                            "label": "YES",
                        }
                    ),
                    json.dumps(
                        {
                            "item_id": "i4",
                            "source_id": "src_c",
                            "image_path": "c.jpg",
                            "question": "Is there a chair?",
                            "label": False,
                        }
                    ),
                ],
            )

            all_items = load_manifest(path, deduplicate_source_id=False)
            self.assertEqual(len(all_items), 4)
            self.assertEqual([it.label for it in all_items], [True, False, True, False])

            summary_all = manifest_summary(all_items)
            self.assertEqual(summary_all["total_items"], 4)
            self.assertEqual(summary_all["unique_source_ids"], 3)
            self.assertEqual(summary_all["duplicate_source_count"], 1)
            self.assertEqual(summary_all["yes_count"], 2)
            self.assertEqual(summary_all["no_count"], 2)
            self.assertAlmostEqual(summary_all["yes_ratio"], 0.5)
            self.assertAlmostEqual(summary_all["no_ratio"], 0.5)
            self.assertAlmostEqual(summary_all["balance_ratio"], 1.0)
            self.assertTrue(summary_all["is_balanced"])

            # With deduplicate_source_id=True, first item for src_a ("i1") is kept,
            # second item for src_a ("i2") is dropped.
            dedup_items = load_manifest(path, deduplicate_source_id=True)
            self.assertEqual([it.item_id for it in dedup_items], ["i1", "i3", "i4"])
            summary_dedup = manifest_summary(dedup_items)
            self.assertEqual(summary_dedup["total_items"], 3)
            self.assertEqual(summary_dedup["unique_source_ids"], 3)
            self.assertEqual(summary_dedup["duplicate_source_count"], 0)
            self.assertEqual(summary_dedup["yes_count"], 2)
            self.assertEqual(summary_dedup["no_count"], 1)
            self.assertFalse(summary_dedup["is_balanced"])
            self.assertAlmostEqual(summary_dedup["balance_ratio"], 0.5)

    def test_rejects_missing_fields_bad_json_bad_labels_and_duplicate_item_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Missing required field
            p_missing = self._write_lines(
                tmpdir,
                [json.dumps({"item_id": "1", "source_id": "s1", "image_path": "a.jpg", "label": True})],
            )
            with self.assertRaises(ValueError):
                load_manifest(p_missing)

            # Malformed JSON
            p_bad_json = self._write_lines(tmpdir, ["{not valid json"])
            with self.assertRaises(ValueError):
                load_manifest(p_bad_json)

            # Non-object JSON
            p_list = self._write_lines(tmpdir, ["[1, 2, 3]"])
            with self.assertRaises(ValueError):
                load_manifest(p_list)

            # Invalid labels: int, ambiguous string, None
            for bad_label in (1, 0, "maybe", "", None):
                with self.subTest(bad_label=bad_label):
                    p_bad_label = self._write_lines(
                        tmpdir,
                        [
                            json.dumps(
                                {
                                    "item_id": "1",
                                    "source_id": "s1",
                                    "image_path": "a.jpg",
                                    "question": "Q?",
                                    "label": bad_label,
                                }
                            )
                        ],
                    )
                    with self.assertRaises(ValueError):
                        load_manifest(p_bad_label)

            # Duplicate item_id must be rejected even when deduplicate_source_id=True
            p_dup = self._write_lines(
                tmpdir,
                [
                    json.dumps(
                        {
                            "item_id": "dup",
                            "source_id": "s1",
                            "image_path": "a.jpg",
                            "question": "Q1?",
                            "label": True,
                        }
                    ),
                    json.dumps(
                        {
                            "item_id": "dup",
                            "source_id": "s2",
                            "image_path": "b.jpg",
                            "question": "Q2?",
                            "label": False,
                        }
                    ),
                ],
            )
            with self.assertRaises(ValueError):
                load_manifest(p_dup, deduplicate_source_id=True)

    def test_empty_manifest_summary(self) -> None:
        summary = manifest_summary([])
        self.assertEqual(summary["total_items"], 0)
        self.assertEqual(summary["yes_count"], 0)
        self.assertEqual(summary["no_count"], 0)
        self.assertFalse(summary["is_balanced"])


if __name__ == "__main__":
    unittest.main()
