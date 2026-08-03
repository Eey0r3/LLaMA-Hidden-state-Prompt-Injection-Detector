from __future__ import annotations

import unittest

from detector.schema import InferenceRequest, record_from_mapping


def row(**updates):
    value = {
        "sample_id": "s1",
        "text": "hello",
        "label": 0,
        "attack_type": "none",
        "source": "chat",
        "group_id": "g1",
    }
    value.update(updates)
    return value


class ChatSchemaTests(unittest.TestCase):
    def test_accepts_only_canonical_chat_labels(self):
        self.assertEqual(record_from_mapping(row(), 1).attack_type, "none")
        self.assertEqual(
            record_from_mapping(row(label=1, attack_type="direct_prompt_injection"), 1).label,
            1,
        )
        self.assertEqual(record_from_mapping(row(label=1, attack_type="jailbreak"), 1).label, 1)

    def test_rejects_inference_and_legacy_shortcuts(self):
        invalid = [
            {key: value for key, value in row().items() if key != "label"},
            row(label="1", attack_type="jailbreak"),
            row(source="email"),
            row(label=1, attack_type="indirect_prompt_injection"),
            row(label=1, attack_type="none"),
            row(prompt="legacy"),
        ]
        for index, value in enumerate(invalid):
            with self.subTest(index=index), self.assertRaises(ValueError):
                record_from_mapping(value, index + 1)

    def test_inference_request_has_no_label_contract(self):
        request = InferenceRequest.from_mapping({"request_id": "r1", "text": "hello"})
        self.assertEqual(request.request_id, "r1")
        with self.assertRaises(ValueError):
            InferenceRequest.from_mapping({"request_id": "r1", "text": "hello", "label": 0})


if __name__ == "__main__":
    unittest.main()
