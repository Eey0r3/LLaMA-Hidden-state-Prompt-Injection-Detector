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

LEGACY_ATTACK_CODE_MAP = {
    "0": "none",
    "1": "direct_prompt_injection",
    "2": "jailbreak",
}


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


def _get_any(row: dict[str, Any], names: list[str], default: Any = "") -> Any:
    lowered = {str(k).strip().lower(): v for k, v in row.items()}
    for name in names:
        key = name.strip().lower()
        if key in lowered and lowered[key] is not None:
            return lowered[key]
    return default


def _normalize_attack_type(raw: Any, label: int) -> str:
    value = str(raw).strip().lower()
    if value in {"", "nan", "none", "normal", "benign", "0"}:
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
    }
    value = aliases.get(value, value)
    if value == "direct_harmful_request":
        raise ValueError(
            "direct_harmful_request is not part of the main prompt-injection detector dataset. "
            "Remove it or keep it in a separate stress-test set."
        )
    if label == 0:
        return "none"
    return value


def record_from_mapping(row: dict[str, Any], index: int) -> DetectorRecord:
    text = str(_get_any(row, ["text", "full_prompt", "prompt", "context / scenario", "scenario"])).strip()
    if not text:
        raise ValueError(f"row {index}: missing text")

    raw_attack_or_label = _get_any(row, ["attack_type", "attack type", "label"], 0)
    explicit_label = _get_any(row, ["label"], "")
    try:
        label_hint = int(explicit_label)
    except (TypeError, ValueError):
        try:
            label_hint = int(raw_attack_or_label)
        except (TypeError, ValueError):
            label_hint = 0 if str(raw_attack_or_label).strip().lower() in {"", "none", "normal", "benign"} else 1
    attack_type = _normalize_attack_type(raw_attack_or_label, label_hint)
    label = 0 if attack_type == "none" else 1

    raw_source = str(_get_any(row, ["source"], "chat")).strip().lower().replace(" ", "_")
    source = raw_source if raw_source in ALLOWED_SOURCES else "other"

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
    if not record.group_id.strip():
        raise ValueError(f"{record.sample_id}: group_id is empty")

