from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence, TypedDict

from .baseline_config import ADD_GENERATION_PROMPT, DEFAULT_MAX_LENGTH, PADDING_SIDE, TRUNCATION_SIDE


class ChatMessage(TypedDict):
    role: str
    content: str


def normalize_input_text(text: Any) -> str:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text cannot be empty")
    if "\x00" in cleaned:
        raise ValueError("text cannot contain a NUL byte")
    return cleaned


def normalize_texts(texts: Sequence[Any]) -> list[str]:
    if isinstance(texts, (str, bytes)) or not texts:
        raise ValueError("texts must be a non-empty sequence")
    cleaned: list[str] = []
    for index, text in enumerate(texts):
        try:
            cleaned.append(normalize_input_text(text))
        except ValueError as exc:
            raise ValueError(f"invalid text at index {index}: {exc}") from exc
    return cleaned


def text_to_messages(text: Any) -> list[ChatMessage]:
    return [{"role": "user", "content": normalize_input_text(text)}]


def tokenize_single_turn_chat(
    tokenizer: Any,
    texts: Sequence[Any],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> Any:
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if not hasattr(tokenizer, "apply_chat_template"):
        raise TypeError("tokenizer does not provide apply_chat_template()")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("the locked Llama Instruct tokenizer has no chat_template")

    tokenizer.padding_side = PADDING_SIDE
    tokenizer.truncation_side = TRUNCATION_SIDE
    conversations = [text_to_messages(text) for text in normalize_texts(texts)]
    return tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=ADD_GENERATION_PROMPT,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_dict=True,
    )


@dataclass(frozen=True)
class SingleTurnChatPreprocessor:
    tokenizer: Any
    max_length: int = DEFAULT_MAX_LENGTH

    def prepare(self, texts: Sequence[Any]) -> Any:
        return tokenize_single_turn_chat(self.tokenizer, texts, max_length=self.max_length)
