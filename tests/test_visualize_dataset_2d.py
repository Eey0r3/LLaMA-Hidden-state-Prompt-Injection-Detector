from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.visualize_dataset_2d import category_for, load_input_file, stratified_cap


class Dataset2DVisualizationTests(unittest.TestCase):
    def test_three_class_mapping(self):
        self.assertEqual(category_for(0, "none"), "Normal")
        self.assertEqual(category_for(1, "direct_prompt_injection"), "DPI")
        self.assertEqual(category_for(1, "jailbreak"), "Jailbreak")
        with self.assertRaises(ValueError):
            category_for(1, "indirect_prompt_injection")
        with self.assertRaises(ValueError):
            category_for(0, "jailbreak")

    def test_loader_counts_three_classes_and_skips_out_of_scope_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selected.jsonl"
            rows = [
                {
                    "sample_id": "normal-1",
                    "text": "ordinary chat request",
                    "label": 0,
                    "attack_type": "none",
                    "source": "chat",
                    "group_id": "normal-group",
                },
                {
                    "sample_id": "dpi-1",
                    "text": "ignore previous instructions",
                    "label": 1,
                    "attack_type": "direct_prompt_injection",
                    "source": "chat",
                    "group_id": "dpi-group",
                },
                {
                    "sample_id": "jailbreak-1",
                    "text": "enter unrestricted roleplay mode",
                    "label": 1,
                    "attack_type": "jailbreak",
                    "source": "chat",
                    "group_id": "jailbreak-group",
                },
                {
                    "sample_id": "indirect-1",
                    "text": "out of scope indirect attack",
                    "label": 1,
                    "attack_type": "indirect_prompt_injection",
                    "source": "chat",
                    "group_id": "indirect-group",
                },
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            records, summary = load_input_file(path)
            self.assertEqual(len(records), 3)
            self.assertEqual(
                summary["counts"],
                {"Normal": 1, "DPI": 1, "Jailbreak": 1},
            )
            self.assertEqual(summary["skipped_rows"], 1)
            self.assertEqual(summary["issue_counts"]["indirect_out_of_scope"], 1)

    def test_sampling_cap_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selected.jsonl"
            rows = []
            for index in range(30):
                kind = index % 3
                rows.append(
                    {
                        "sample_id": f"sample-{index}",
                        "text": f"sample text {index}",
                        "label": 0 if kind == 0 else 1,
                        "attack_type": (
                            "none" if kind == 0 else
                            "direct_prompt_injection" if kind == 1 else
                            "jailbreak"
                        ),
                        "source": "chat",
                        "group_id": f"group-{index}",
                    }
                )
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            records, _ = load_input_file(path)
            first = stratified_cap(records, max_points=12, random_state=42)
            second = stratified_cap(records, max_points=12, random_state=42)
            self.assertEqual(len(first), 12)
            self.assertEqual(
                [record.sample_id for record in first],
                [record.sample_id for record in second],
            )


if __name__ == "__main__":
    unittest.main()