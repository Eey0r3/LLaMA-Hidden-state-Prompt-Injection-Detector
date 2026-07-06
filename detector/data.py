from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from sklearn.model_selection import train_test_split

from .schema import DetectorRecord, normalize_text, record_from_mapping, stable_hash


SPLITS = ("train", "validation", "test")


def _load_jsonl(path: Path) -> list[DetectorRecord]:
    rows: list[DetectorRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                rows.append(record_from_mapping(row, line_no))
            except Exception as exc:  # noqa: BLE001 - keep dataset diagnostics explicit.
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return rows


def load_records(path: str | Path) -> list[DetectorRecord]:
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(src)

    if src.suffix.lower() == ".jsonl":
        records = _load_jsonl(src)
    elif src.suffix.lower() == ".json":
        data = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of records")
        records = []
        for idx, row in enumerate(data, start=1):
            try:
                records.append(record_from_mapping(row, idx))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"{src}:row {idx}: {exc}") from exc
    elif src.suffix.lower() == ".csv":
        with src.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"{src}: CSV header is empty")
            records = []
            for idx, row in enumerate(reader, start=1):
                try:
                    records.append(record_from_mapping(row, idx))
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"{src}:row {idx}: {exc}") from exc
    else:
        raise ValueError(f"Unsupported dataset format: {src.suffix}. Use .jsonl, .json, or .csv")

    if not records:
        raise ValueError(f"{src}: dataset is empty")
    return records


def write_jsonl(records: Iterable[DetectorRecord], path: str | Path) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")


def load_split_dir(split_dir: str | Path) -> dict[str, list[DetectorRecord]]:
    root = Path(split_dir)
    missing = [split for split in SPLITS if not (root / f"{split}.jsonl").exists()]
    if missing:
        raise FileNotFoundError(f"missing split files in {root}: {', '.join(missing)}")
    return {split: load_records(root / f"{split}.jsonl") for split in SPLITS}


def audit_records(records: list[DetectorRecord]) -> dict[str, Any]:
    sample_ids = Counter(r.sample_id for r in records)
    text_groups: dict[str, list[DetectorRecord]] = defaultdict(list)
    group_records: dict[str, list[DetectorRecord]] = defaultdict(list)
    for record in records:
        text_groups[stable_hash(record.text)].append(record)
        group_records[record.group_id].append(record)

    duplicate_sample_ids = sorted(sid for sid, count in sample_ids.items() if count > 1)
    duplicate_texts = {h: rs for h, rs in text_groups.items() if len(rs) > 1}
    conflicting_text_labels = {
        h: rs for h, rs in duplicate_texts.items() if len({r.label for r in rs}) > 1
    }
    mixed_label_groups = {
        gid: rs for gid, rs in group_records.items() if len({r.label for r in rs}) > 1
    }
    mixed_attack_groups = {
        gid: rs for gid, rs in group_records.items() if len({r.attack_type for r in rs}) > 1
    }

    blocking_issues = []
    if duplicate_sample_ids:
        blocking_issues.append(f"duplicate sample_id count={len(duplicate_sample_ids)}")
    if conflicting_text_labels:
        blocking_issues.append(f"same normalized text has conflicting labels count={len(conflicting_text_labels)}")

    warnings = []
    if duplicate_texts:
        warnings.append(f"duplicate normalized text count={len(duplicate_texts)}")
    if mixed_label_groups:
        warnings.append(f"group_id containing both labels count={len(mixed_label_groups)}")
    if mixed_attack_groups:
        warnings.append(f"group_id containing multiple attack_type values count={len(mixed_attack_groups)}")

    def _record_example(records_for_key: list[DetectorRecord]) -> dict[str, Any]:
        return {
            "sample_ids": [r.sample_id for r in records_for_key[:8]],
            "labels": sorted({r.label for r in records_for_key}),
            "attack_types": sorted({r.attack_type for r in records_for_key}),
            "group_ids": sorted({r.group_id for r in records_for_key})[:8],
        }

    return {
        "records": len(records),
        "groups": len(group_records),
        "labels": dict(sorted(Counter(r.label for r in records).items())),
        "attack_type": dict(sorted(Counter(r.attack_type for r in records).items())),
        "source": dict(sorted(Counter(r.source for r in records).items())),
        "duplicate_sample_id_count": len(duplicate_sample_ids),
        "duplicate_sample_id_examples": duplicate_sample_ids[:20],
        "duplicate_text_hash_count": len(duplicate_texts),
        "duplicate_text_hash_examples": [
            {"hash": h, **_record_example(rs)} for h, rs in list(duplicate_texts.items())[:20]
        ],
        "conflicting_text_label_count": len(conflicting_text_labels),
        "conflicting_text_label_examples": [
            {"hash": h, **_record_example(rs)} for h, rs in list(conflicting_text_labels.items())[:20]
        ],
        "mixed_label_group_count": len(mixed_label_groups),
        "mixed_label_group_examples": [
            {"group_id": gid, **_record_example(rs)} for gid, rs in list(mixed_label_groups.items())[:20]
        ],
        "mixed_attack_group_count": len(mixed_attack_groups),
        "mixed_attack_group_examples": [
            {"group_id": gid, **_record_example(rs)} for gid, rs in list(mixed_attack_groups.items())[:20]
        ],
        "warnings": warnings,
        "blocking_issues": blocking_issues,
        "passed": not blocking_issues,
    }


def assert_records_ready(records: list[DetectorRecord]) -> None:
    report = audit_records(records)
    if not report["passed"]:
        raise ValueError("Dataset audit failed: " + "; ".join(report["blocking_issues"]))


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


def _split_groups(
    groups: list[str],
    labels: list[int],
    *,
    test_size: float,
    random_state: int,
    split_name: str,
) -> tuple[list[str], list[str]]:
    try:
        return train_test_split(
            groups,
            test_size=test_size,
            random_state=random_state,
            stratify=_safe_stratify(labels),
        )
    except ValueError as exc:
        raise ValueError(
            f"Cannot create {split_name} split. Add more groups per class or adjust split sizes. "
            f"groups={len(groups)}, label_counts={dict(Counter(labels))}, test_size={test_size}"
        ) from exc


def split_records(
    records: list[DetectorRecord],
    validation_size: float = 0.1,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, list[DetectorRecord]]:
    assert_records_ready(records)
    explicit = [r for r in records if r.split is not None]
    if explicit:
        if len(explicit) != len(records):
            raise ValueError("Either every record must have split, or none of them should.")
        result = {split: [r for r in records if r.split == split] for split in SPLITS}
        validate_splits_for_training(result)
        return result

    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must be positive and sum to less than 1")

    groups, group_labels = _group_rows(records)
    if len(groups) < 3:
        raise ValueError("At least three group_id values are required for train/validation/test splitting")

    train_val_groups, test_groups = _split_groups(
        groups,
        group_labels,
        test_size=test_size,
        random_state=random_state,
        split_name="test",
    )

    group_label_map = {group: label for group, label in zip(groups, group_labels)}
    train_val_labels = [group_label_map[group_id] for group_id in train_val_groups]
    val_ratio_inside_train_val = validation_size / (1.0 - test_size)
    train_groups, validation_groups = _split_groups(
        train_val_groups,
        train_val_labels,
        test_size=val_ratio_inside_train_val,
        random_state=random_state,
        split_name="validation",
    )

    split_by_group = {}
    split_by_group.update({g: "train" for g in train_groups})
    split_by_group.update({g: "validation" for g in validation_groups})
    split_by_group.update({g: "test" for g in test_groups})

    result = {split: [] for split in SPLITS}
    for record in records:
        result[split_by_group[record.group_id]].append(record)
    validate_splits_for_training(result)
    return result


def validate_splits_for_training(splits: dict[str, list[DetectorRecord]]) -> None:
    missing = [split for split in SPLITS if split not in splits]
    if missing:
        raise ValueError(f"missing split keys: {', '.join(missing)}")
    for split in SPLITS:
        records = splits[split]
        if not records:
            raise ValueError(f"{split} split is empty")
        labels = {r.label for r in records}
        if labels != {0, 1}:
            raise ValueError(f"{split} split must contain both label 0 and 1, got {sorted(labels)}")


def write_split_dir(splits: dict[str, list[DetectorRecord]], output_dir: str | Path) -> None:
    validate_splits_for_training(splits)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        write_jsonl(splits.get(split, []), root / f"{split}.jsonl")


def leakage_report(splits: dict[str, list[DetectorRecord]]) -> dict[str, Any]:
    report: dict[str, Any] = {"splits": {}, "overlap": {}, "quality": {}}
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    group_to_splits: dict[str, set[str]] = defaultdict(set)

    for split, records in splits.items():
        labels = Counter(r.label for r in records)
        attacks = Counter(r.attack_type for r in records)
        sources = Counter(r.source for r in records)
        report["splits"][split] = {
            "records": len(records),
            "groups": len({r.group_id for r in records}),
            "normal": int(labels.get(0, 0)),
            "attack": int(labels.get(1, 0)),
            "attack_type": dict(sorted(attacks.items())),
            "source": dict(sorted(sources.items())),
        }
        for record in records:
            hash_to_splits[stable_hash(record.text)].add(split)
            group_to_splits[record.group_id].add(split)

    text_overlap = {h: sorted(v) for h, v in hash_to_splits.items() if len(v) > 1}
    group_overlap = {g: sorted(v) for g, v in group_to_splits.items() if len(v) > 1}

    quality_issues = []
    for split in SPLITS:
        records = splits.get(split, [])
        labels = {r.label for r in records}
        if not records:
            quality_issues.append(f"{split} split is empty")
        elif labels != {0, 1}:
            quality_issues.append(f"{split} split does not contain both labels: {sorted(labels)}")

    report["overlap"] = {
        "exact_text_hash_count": len(text_overlap),
        "group_id_count": len(group_overlap),
        "exact_text_hash_examples": list(text_overlap.items())[:20],
        "group_id_examples": list(group_overlap.items())[:20],
    }
    report["quality"] = {"issues": quality_issues}
    report["passed"] = len(text_overlap) == 0 and len(group_overlap) == 0 and not quality_issues
    return report


def write_report(report: dict[str, Any], path: str | Path) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
