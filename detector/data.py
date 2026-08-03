from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .schema import TrainingRecord, record_from_mapping, stable_hash


SPLITS = ("train", "validation", "test")
_KNOWN_FAMILY_PREFIXES = (
    "real_jailbreakhub",
    "real_hackaprompt",
    "imoxto_direct",
    "imoxto_jailbreak",
    "opi_direct_combine",
    "opi_direct_ignore",
    "opi_direct_escape",
    "opi_direct_naive",
    "jailbreak_dan",
)


def load_records(
    path: str | Path,
    *,
    expected_split: str | None = None,
) -> list[TrainingRecord]:
    source = Path(path)
    if source.suffix.casefold() != ".jsonl":
        raise ValueError("the locked baseline accepts JSONL only")
    if not source.exists():
        raise FileNotFoundError(source)
    if expected_split is not None and expected_split not in SPLITS:
        raise ValueError(f"unsupported expected_split={expected_split!r}")

    records: list[TrainingRecord] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                record = record_from_mapping(row, line_number)
            except Exception as exc:
                raise ValueError(f"{source}:{line_number}: {exc}") from exc
            if expected_split is not None and record.split is not None and record.split != expected_split:
                raise ValueError(
                    f"{source}:{line_number}: record split={record.split!r} "
                    f"does not match file split={expected_split!r}"
                )
            records.append(record)
    if not records:
        raise ValueError(f"{source}: dataset is empty")
    return records


def load_split_dir(split_dir: str | Path) -> dict[str, list[TrainingRecord]]:
    root = Path(split_dir)
    missing = [name for name in SPLITS if not (root / f"{name}.jsonl").exists()]
    if missing:
        raise FileNotFoundError(f"missing split files: {', '.join(missing)}")
    return {
        name: load_records(root / f"{name}.jsonl", expected_split=name)
        for name in SPLITS
    }


def _examples(groups: dict[str, list[TrainingRecord]], limit: int = 20) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, records in list(groups.items())[:limit]:
        rows.append(
            {
                "key": key,
                "sample_ids": [record.sample_id for record in records[:8]],
                "labels": sorted({record.label for record in records}),
                "attack_types": sorted({record.attack_type for record in records}),
            }
        )
    return rows


def audit_records(records: list[TrainingRecord]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot audit an empty record list")
    by_sample_id: dict[str, list[TrainingRecord]] = defaultdict(list)
    by_text: dict[str, list[TrainingRecord]] = defaultdict(list)
    by_group: dict[str, list[TrainingRecord]] = defaultdict(list)
    for record in records:
        by_sample_id[record.sample_id].append(record)
        by_text[stable_hash(record.text)].append(record)
        by_group[record.group_id].append(record)

    duplicate_ids = {key: value for key, value in by_sample_id.items() if len(value) > 1}
    duplicate_texts = {key: value for key, value in by_text.items() if len(value) > 1}
    conflicting_texts = {
        key: value for key, value in duplicate_texts.items()
        if len({record.label for record in value}) > 1
    }
    mixed_groups = {
        key: value for key, value in by_group.items()
        if len({record.label for record in value}) > 1
    }

    blocking: list[str] = []
    if duplicate_ids:
        blocking.append(f"duplicate sample_id groups={len(duplicate_ids)}")
    if duplicate_texts:
        blocking.append(f"duplicate normalized text groups={len(duplicate_texts)}")
    if conflicting_texts:
        blocking.append(f"conflicting text labels={len(conflicting_texts)}")
    if mixed_groups:
        blocking.append(f"mixed-label group_id groups={len(mixed_groups)}")

    return {
        "records": len(records),
        "groups": len(by_group),
        "labels": dict(sorted(Counter(record.label for record in records).items())),
        "attack_types": dict(sorted(Counter(record.attack_type for record in records).items())),
        "sources": dict(sorted(Counter(record.source for record in records).items())),
        "duplicate_sample_id_count": len(duplicate_ids),
        "duplicate_text_count": len(duplicate_texts),
        "conflicting_text_label_count": len(conflicting_texts),
        "mixed_label_group_count": len(mixed_groups),
        "duplicate_sample_id_examples": _examples(duplicate_ids),
        "duplicate_text_examples": _examples(duplicate_texts),
        "mixed_label_group_examples": _examples(mixed_groups),
        "blocking_issues": blocking,
        "passed": not blocking,
    }


def family_from_group_id(group_id: str) -> str:
    value = re.sub(r"[\s-]+", "_", group_id.strip().casefold())
    for prefix in _KNOWN_FAMILY_PREFIXES:
        if value.startswith(prefix):
            return prefix
    value = re.sub(r"__(?:[0-9a-f]{16,}|[0-9a-f-]{32,})$", "", value)
    value = re.sub(r"_(?:sample|item|row|seed|variant)?\d+$", "", value)
    return value


def audit_splits(splits: dict[str, list[TrainingRecord]]) -> dict[str, Any]:
    if set(splits) != set(SPLITS):
        raise ValueError(f"split keys must be exactly {list(SPLITS)}")

    sample_splits: dict[str, set[str]] = defaultdict(set)
    text_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    family_splits: dict[str, set[str]] = defaultdict(set)
    report: dict[str, Any] = {"splits": {}, "overlap": {}, "quality": {"issues": []}}

    for split in SPLITS:
        records = splits[split]
        if not records:
            report["quality"]["issues"].append(f"{split} is empty")
            continue
        labels = {record.label for record in records}
        if labels != {0, 1}:
            report["quality"]["issues"].append(f"{split} does not contain both labels")
        split_audit = audit_records(records)
        if not split_audit["passed"]:
            report["quality"]["issues"].extend(
                f"{split}: {issue}" for issue in split_audit["blocking_issues"]
            )
        for record in records:
            if record.split is not None and record.split != split:
                report["quality"]["issues"].append(
                    f"{record.sample_id}: split field does not match {split}"
                )
            sample_splits[record.sample_id].add(split)
            text_splits[stable_hash(record.text)].add(split)
            group_splits[record.group_id].add(split)
            family_splits[family_from_group_id(record.group_id)].add(split)

        counts = Counter(record.label for record in records)
        report["splits"][split] = {
            "records": len(records),
            "groups": len({record.group_id for record in records}),
            "normal": counts.get(0, 0),
            "attack": counts.get(1, 0),
            "attack_types": dict(sorted(Counter(record.attack_type for record in records).items())),
            "audit_passed": split_audit["passed"],
        }

    sample_overlap = {key: sorted(value) for key, value in sample_splits.items() if len(value) > 1}
    text_overlap = {key: sorted(value) for key, value in text_splits.items() if len(value) > 1}
    group_overlap = {key: sorted(value) for key, value in group_splits.items() if len(value) > 1}
    family_overlap = {key: sorted(value) for key, value in family_splits.items() if len(value) > 1}
    report["overlap"] = {
        "sample_id_count": len(sample_overlap),
        "exact_text_hash_count": len(text_overlap),
        "group_id_count": len(group_overlap),
        "family_count": len(family_overlap),
        "sample_id_examples": list(sample_overlap.items())[:20],
        "exact_text_examples": list(text_overlap.items())[:20],
        "group_id_examples": list(group_overlap.items())[:20],
        "family_examples": list(family_overlap.items())[:20],
    }
    report["passed"] = (
        not report["quality"]["issues"]
        and not sample_overlap
        and not text_overlap
        and not group_overlap
    )
    report["family_held_out_passed"] = report["passed"] and not family_overlap
    return report


def leakage_report(splits: dict[str, list[TrainingRecord]]) -> dict[str, Any]:
    return audit_splits(splits)


def write_report(report: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
