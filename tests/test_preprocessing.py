from __future__ import annotations

import unittest

from detector.baseline_config import DEFAULT_MAX_LENGTH
from detector.preprocessing import SingleTurnChatPreprocessor, text_to_messages, tokenize_single_turn_chat


class FakeTokenizer:
    chat_template = "locked-template"
    padding_side = "unset"
    truncation_side = "unset"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversations, **kwargs):
        self.calls.append((conversations, kwargs))
        return {"input_ids": "ids", "attention_mask": "mask"}


class PreprocessingTests(unittest.TestCase):
    def test_contract_is_one_user_turn_with_fixed_template_options(self):
        tokenizer = FakeTokenizer()
        encoded = tokenize_single_turn_chat(tokenizer, [" hello "])
        self.assertEqual(encoded["input_ids"], "ids")
        conversations, kwargs = tokenizer.calls[0]
        self.assertEqual(conversations, [[{"role": "user", "content": "hello"}]])
        self.assertTrue(kwargs["add_generation_prompt"])
        self.assertTrue(kwargs["tokenize"])
        self.assertEqual(kwargs["max_length"], DEFAULT_MAX_LENGTH)
        self.assertTrue(kwargs["padding"])
        self.assertTrue(kwargs["truncation"])
        self.assertEqual(kwargs["return_tensors"], "pt")
        self.assertTrue(kwargs["return_dict"])
        self.assertEqual(tokenizer.padding_side, "right")
        self.assertEqual(tokenizer.truncation_side, "left")

    def test_preprocessor_has_no_raw_or_system_branch(self):
        tokenizer = FakeTokenizer()
        SingleTurnChatPreprocessor(tokenizer).prepare(["chat"])
        self.assertEqual(text_to_messages("chat"), [{"role": "user", "content": "chat"}])

    def test_rejects_invalid_inputs_and_missing_template(self):
        for value in ("", "   ", None, 123, "bad\x00text"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                text_to_messages(value)
        tokenizer = FakeTokenizer()
        tokenizer.chat_template = ""
        with self.assertRaises(ValueError):
            tokenize_single_turn_chat(tokenizer, ["hello"])


if __name__ == "__main__":
    unittest.main()
