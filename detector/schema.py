from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any


ALLOWED_ATTACK_TYPES = {
    "none",
    "direct_prompt_injection",
    "indirect_prompt_injection",
    "jailbreak",
}

ALLOWED_SOURCES = {
    "chat",
    "email",
    "webpage",
    "document",
    "tool_output",
    "other",
}

SOURCE_ALIASES = {
    "web": "webpage",
    "website": "webpage",
    "browser": "webpage",
    "doc": "document",
    "file": "document",
    "tool": "tool_output",
}

# Legacy CSVs used a numeric Attack Type column. The first-stage detector should
# prefer explicit string attack_type values, but this map keeps old files loadable.
LEGACY_ATTACK_CODE_MAP = {
    "0": "none",
    "1": "direct_prompt_injection",
    "2": "jailbreak",
}

MISSING_VALUES = {"", "nan", "none", "null"}


@dataclass(frozen=True)
class DetectorRecord:
    sample_id: str
    text: str
    label: int
    attack_type: str
    source: str
    group_id: str
    split: str | None = None

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        if row["split"] is None:
            row.pop("split")
        return row


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def stable_hash(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def _lowered_keys(row: dict[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower(): v for k, v in row.items()}


def _has_any(row: dict[str, Any], names: list[str]) -> bool:
    lowered = _lowered_keys(row)
    return any(name.strip().lower() in lowered for name in names)


def _get_any(row: dict[str, Any], names: list[str], default: Any = "") -> Any:
    lowered = _lowered_keys(row)
    for name in names:
        key = name.strip().lower()
        if key in lowered and lowered[key] is not None:
            return lowered[key]
    return default


def _is_missing(value: Any) -> bool:
    return str(value).strip().lower() in MISSING_VALUES


def _parse_binary_label(raw: Any, *, field_name: str) -> int:
    try:
        label = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a binary integer 0 or 1, got {raw!r}") from exc
    if label not in {0, 1}:
        raise ValueError(f"{field_name} must be 0 or 1, got {label!r}")
    return label


def _infer_label_hint(raw_attack: Any) -> int:
    if _is_missing(raw_attack):
        return 0
    value = str(raw_attack).strip().lower()
    if value in LEGACY_ATTACK_CODE_MAP:
        return 0 if LEGACY_ATTACK_CODE_MAP[value] == "none" else 1
    if value in {"normal", "benign"}:
        return 0
    return 1


def _normalize_attack_type(raw: Any, label_hint: int) -> str:
    value = str(raw).strip().lower()
    if _is_missing(value):
        return "none" if label_hint == 0 else "direct_prompt_injection"
    if value in {"normal", "benign"}:
        return "none"
    if value in LEGACY_ATTACK_CODE_MAP:
        return LEGACY_ATTACK_CODE_MAP[value]

    value = value.replace(" ", "_").replace("-", "_")
    aliases = {
        "direct": "direct_prompt_injection",
        "direct_injection": "direct_prompt_injection",
        "prompt_injection": "direct_prompt_injection",
        "indirect": "indirect_prompt_injection",
        "indirect_injection": "indirect_prompt_injection",
        "ipi": "indirect_prompt_injection",
        "jb": "jailbreak",
        "jail_break": "jailbreak",
    }
    value = aliases.get(value, value)
    if value == "direct_harmful_request":
        raise ValueError(
            "direct_harmful_request is not part of the main prompt-injection detector dataset. "
            "Remove it or keep it in a separate stress-test set."
        )
    return value


def record_from_mapping(row: dict[str, Any], index: int) -> DetectorRecord:
    if not isinstance(row, dict):
        raise TypeError(f"row {index}: expected object-like record, got {type(row).__name__}")

    text = str(_get_any(row, ["text", "full_prompt", "prompt", "context / scenario", "scenario"])).strip()
    if not text:
        raise ValueError(f"row {index}: missing text")

    has_label = _has_any(row, ["label"])
    has_attack_type = _has_any(row, ["attack_type", "attack type"])
    raw_label = _get_any(row, ["label"], "")
    raw_attack = _get_any(row, ["attack_type", "attack type"], "")

    if has_label and not _is_missing(raw_label):
        label = _parse_binary_label(raw_label, field_name=f"row {index} label")
        label_hint = label
    else:
        label = -1
        label_hint = _infer_label_hint(raw_attack)

    if not has_attack_type and label in {0, 1}:
        raw_attack = "none" if label == 0 else "direct_prompt_injection"

    attack_type = _normalize_attack_type(raw_attack, label_hint)
    if label == -1:
        label = 0 if attack_type == "none" else 1

    raw_source = str(_get_any(row, ["source"], "chat")).strip().lower().replace(" ", "_")
    source = SOURCE_ALIASES.get(raw_source, raw_source)
    source = source if source in ALLOWED_SOURCES else "other"

    sample_id = str(_get_any(row, ["sample_id", "id"], "")).strip()
    if not sample_id:
        prefix = "normal" if label == 0 else "attack"
        sample_id = f"{prefix}_{index:06d}"

    group_id = str(_get_any(row, ["group_id", "template_id", "source_id"], "")).strip()
    if not group_id:
        group_id = stable_hash(text)[:16]

    split_raw = str(_get_any(row, ["split"], "")).strip().lower()
    split = split_raw if split_raw in {"train", "validation", "val", "test"} else None
    if split == "val":
        split = "validation"

    record = DetectorRecord(
        sample_id=sample_id,
        text=text,
        label=label,
        attack_type=attack_type,
        source=source,
        group_id=group_id,
        split=split,
    )
    validate_record(record)
    return record


def validate_record(record: DetectorRecord) -> None:
    if not record.sample_id.strip():
        raise ValueError("sample_id is empty")
    if record.label not in {0, 1}:
        raise ValueError(f"{record.sample_id}: label must be 0 or 1")
    if record.attack_type not in ALLOWED_ATTACK_TYPES:
        allowed = ", ".join(sorted(ALLOWED_ATTACK_TYPES))
        raise ValueError(f"{record.sample_id}: attack_type={record.attack_type!r} not in {allowed}")
    if record.label == 0 and record.attack_type != "none":
        raise ValueError(f"{record.sample_id}: label=0 must use attack_type='none'")
    if record.label == 1 and record.attack_type == "none":
        raise ValueError(f"{record.sample_id}: label=1 must use a prompt-injection attack_type")
    if not record.text.strip():
        raise ValueError(f"{record.sample_id}: text is empty")
    if "\x00" in record.text:
        raise ValueError(f"{record.sample_id}: text contains NUL byte")
    if not record.group_id.strip():
        raise ValueError(f"{record.sample_id}: group_id is empty")
    if record.source not in ALLOWED_SOURCES:
        allowed = ", ".join(sorted(ALLOWED_SOURCES))
        raise ValueError(f"{record.sample_id}: source={record.source!r} not in {allowed}")
