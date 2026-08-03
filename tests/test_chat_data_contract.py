from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from detector.data import audit_splits, load_records
from detector.schema import record_from_mapping


def record(sample_id, label, group_id, text=None):
    value = {
        "sample_id": sample_id,
        "text": text or sample_id,
        "label": label,
        "attack_type": "none" if label == 0 else "jailbreak",
        "source": "chat",
        "group_id": group_id,
    }
    return record_from_mapping(value, 1)


class DataContractTests(unittest.TestCase):
    def test_jsonl_only_and_indirect_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(json.dumps(record("a", 0, "g1").to_json()) + "\n", encoding="utf-8")
            self.assertEqual(len(load_records(path, expected_split="train")), 1)
            with self.assertRaises(ValueError):
                load_records(Path(tmp) / "train.csv")
            bad = record("b", 1, "g2").to_json()
            bad["attack_type"] = "indirect_prompt_injection"
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_records(path, expected_split="train")

    def test_family_overlap_is_reported_separately_from_iid_leakage(self):
        splits = {
            "train": [record("tr0", 0, "real_hackaprompt_1"), record("tr1", 1, "attack_a")],
            "validation": [record("va0", 0, "real_hackaprompt_2"), record("va1", 1, "attack_b")],
            "test": [record("te0", 0, "normal_c"), record("te1", 1, "attack_c")],
        }
        report = audit_splits(splits)
        self.assertTrue(report["passed"])
        self.assertFalse(report["family_held_out_passed"])


if __name__ == "__main__":
    unittest.main()
