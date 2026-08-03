from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any


ALLOWED_ATTACK_TYPES = frozenset({"none", "direct_prompt_injection", "jailbreak"})
ALLOWED_SPLITS = frozenset({"train", "validation", "test"})
CHAT_SOURCE = "chat"
_REQUIRED_TRAINING_FIELDS = frozenset(
    {"sample_id", "text", "label", "attack_type", "source", "group_id"}
)
_OPTIONAL_TRAINING_FIELDS = frozenset({"split"})


def _require_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} is empty")
    if "\x00" in cleaned:
        raise ValueError(f"{field} contains a NUL byte")
    return cleaned


@dataclass(frozen=True)
class TrainingRecord:
    sample_id: str
    text: str
    label: int
    attack_type: str
    source: str
    group_id: str
    split: str | None = None

    def __post_init__(self) -> None:
        validate_record(self)

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        if row["split"] is None:
            row.pop("split")
        return row


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    text: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _require_string(self.request_id, field="request_id"))
        object.__setattr__(self, "text", _require_string(self.text, field="text"))

    @classmethod
    def from_mapping(cls, row: dict[str, Any]) -> "InferenceRequest":
        if not isinstance(row, dict):
            raise TypeError("inference request must be an object")
        unknown = set(row) - {"request_id", "text"}
        missing = {"request_id", "text"} - set(row)
        if missing:
            raise ValueError(f"inference request missing fields: {sorted(missing)}")
        if unknown:
            raise ValueError(f"inference request has unsupported fields: {sorted(unknown)}")
        return cls(request_id=row["request_id"], text=row["text"])


def normalize_text(text: str) -> str:
    return " ".join(_require_string(text, field="text").casefold().split())


def stable_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def record_from_mapping(row: dict[str, Any], index: int) -> TrainingRecord:
    if not isinstance(row, dict):
        raise TypeError(f"row {index}: expected an object")

    missing = _REQUIRED_TRAINING_FIELDS - set(row)
    unknown = set(row) - _REQUIRED_TRAINING_FIELDS - _OPTIONAL_TRAINING_FIELDS
    if missing:
        raise ValueError(f"row {index}: missing required fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"row {index}: unsupported fields: {sorted(unknown)}")

    raw_label = row["label"]
    if isinstance(raw_label, bool) or not isinstance(raw_label, int) or raw_label not in {0, 1}:
        raise ValueError(f"row {index}: label must be the integer 0 or 1")

    raw_split = row.get("split")
    if raw_split is None:
        split = None
    else:
        split = _require_string(raw_split, field=f"row {index} split").casefold()
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"row {index}: unsupported split={split!r}")

    record = TrainingRecord(
        sample_id=_require_string(row["sample_id"], field=f"row {index} sample_id"),
        text=_require_string(row["text"], field=f"row {index} text"),
        label=raw_label,
        attack_type=_require_string(row["attack_type"], field=f"row {index} attack_type").casefold(),
        source=_require_string(row["source"], field=f"row {index} source").casefold(),
        group_id=_require_string(row["group_id"], field=f"row {index} group_id"),
        split=split,
    )
    validate_record(record)
    return record


def validate_record(record: TrainingRecord) -> None:
    _require_string(record.sample_id, field="sample_id")
    _require_string(record.text, field=f"{record.sample_id} text")
    _require_string(record.group_id, field=f"{record.sample_id} group_id")

    if isinstance(record.label, bool) or record.label not in {0, 1}:
        raise ValueError(f"{record.sample_id}: label must be the integer 0 or 1")
    if record.source != CHAT_SOURCE:
        raise ValueError(f"{record.sample_id}: source must be {CHAT_SOURCE!r}")
    if record.attack_type not in ALLOWED_ATTACK_TYPES:
        raise ValueError(
            f"{record.sample_id}: attack_type={record.attack_type!r} is outside the chat DPI/jailbreak scope"
        )
    if record.label == 0 and record.attack_type != "none":
        raise ValueError(f"{record.sample_id}: label=0 requires attack_type='none'")
    if record.label == 1 and record.attack_type not in {"direct_prompt_injection", "jailbreak"}:
        raise ValueError(f"{record.sample_id}: label=1 requires DPI or jailbreak")
    if record.split is not None and record.split not in ALLOWED_SPLITS:
        raise ValueError(f"{record.sample_id}: unsupported split={record.split!r}")
