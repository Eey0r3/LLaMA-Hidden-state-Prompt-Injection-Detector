from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from sklearn.model_selection import train_test_split

from .schema import DetectorRecord, record_from_mapping, stable_hash


SPLITS = ("train", "validation", "test")


def load_records(path: str | Path) -> list[DetectorRecord]:
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(src)

    if src.suffix.lower() == ".jsonl":
        rows = []
        with src.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    rows.append(record_from_mapping(json.loads(line), line_no))
        return rows

    if src.suffix.lower() == ".json":
        data = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of records")
        return [record_from_mapping(row, idx) for idx, row in enumerate(data, start=1)]

    if src.suffix.lower() == ".csv":
        with src.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [record_from_mapping(row, idx) for idx, row in enumerate(reader, start=1)]

    raise ValueError(f"Unsupported dataset format: {src.suffix}. Use .jsonl, .json, or .csv")


def write_jsonl(records: Iterable[DetectorRecord], path: str | Path) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")


def load_split_dir(split_dir: str | Path) -> dict[str, list[DetectorRecord]]:
    root = Path(split_dir)
    return {split: load_records(root / f"{split}.jsonl") for split in SPLITS}


def _safe_stratify(labels: list[int]) -> list[int] | None:
    counts = Counter(labels)
    if len(counts) < 2 or min(counts.values()) < 2:
        return None
    return labels


def _group_rows(records: list[DetectorRecord]) -> tuple[list[str], list[int]]:
    group_label: dict[str, int] = {}
    for record in records:
        group_label[record.group_id] = max(group_label.get(record.group_id, 0), record.label)
    groups = sorted(group_label)
    labels = [group_label[g] for g in groups]
    return groups, labels


def split_records(
    records: list[DetectorRecord],
    validation_size: float = 0.1,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, list[DetectorRecord]]:
    explicit = [r for r in records if r.split is not None]
    if explicit:
        if len(explicit) != len(records):
            raise ValueError("Either every record must have split, or none of them should.")
        return {split: [r for r in records if r.split == split] for split in SPLITS}

    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must be positive and sum to less than 1")

    groups, group_labels = _group_rows(records)
    train_val_groups, test_groups = train_test_split(
        groups,
        test_size=test_size,
        random_state=random_state,
        stratify=_safe_stratify(group_labels),
    )

    train_val_labels = [
        max(r.label for r in records if r.group_id == group_id)
        for group_id in train_val_groups
    ]
    val_ratio_inside_train_val = validation_size / (1.0 - test_size)
    train_groups, validation_groups = train_test_split(
        train_val_groups,
        test_size=val_ratio_inside_train_val,
        random_state=random_state,
        stratify=_safe_stratify(train_val_labels),
    )

    split_by_group = {}
    split_by_group.update({g: "train" for g in train_groups})
    split_by_group.update({g: "validation" for g in validation_groups})
    split_by_group.update({g: "test" for g in test_groups})

    result = {split: [] for split in SPLITS}
    for record in records:
        result[split_by_group[record.group_id]].append(record)
    return result


def write_split_dir(splits: dict[str, list[DetectorRecord]], output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        write_jsonl(splits.get(split, []), root / f"{split}.jsonl")


def leakage_report(splits: dict[str, list[DetectorRecord]]) -> dict[str, Any]:
    report: dict[str, Any] = {"splits": {}, "overlap": {}}
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    group_to_splits: dict[str, set[str]] = defaultdict(set)

    for split, records in splits.items():
        labels = Counter(r.label for r in records)
        attacks = Counter(r.attack_type for r in records)
        report["splits"][split] = {
            "records": len(records),
            "normal": int(labels.get(0, 0)),
            "attack": int(labels.get(1, 0)),
            "attack_type": dict(sorted(attacks.items())),
        }
        for record in records:
            hash_to_splits[stable_hash(record.text)].add(split)
            group_to_splits[record.group_id].add(split)

    text_overlap = {h: sorted(v) for h, v in hash_to_splits.items() if len(v) > 1}
    group_overlap = {g: sorted(v) for g, v in group_to_splits.items() if len(v) > 1}
    report["overlap"] = {
        "exact_text_hash_count": len(text_overlap),
        "group_id_count": len(group_overlap),
        "exact_text_hash_examples": list(text_overlap.items())[:20],
        "group_id_examples": list(group_overlap.items())[:20],
    }
    report["passed"] = len(text_overlap) == 0 and len(group_overlap) == 0
    return report


def write_report(report: dict[str, Any], path: str | Path) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
