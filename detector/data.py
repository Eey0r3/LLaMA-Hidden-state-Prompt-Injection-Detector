from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from sklearn.model_selection import train_test_split

from .schema import DetectorRecord, record_from_mapping, stable_hash


SPLITS = ("train", "validation", "test")


def new_load_repair_report() -> dict[str, Any]:
    return {
        "nul_policy": "fail",
        "nul_byte_count": 0,
        "nul_record_count": 0,
        "nul_field_count": 0,
        "nul_examples": [],
    }


def _record_nul_repair(
    report: dict[str, Any] | None,
    *,
    path: Path,
    row_index: int,
    field: str,
    value: str,
) -> None:
    if report is None:
        return
    count = value.count("\x00")
    report["nul_byte_count"] = int(report.get("nul_byte_count", 0)) + count
    report["nul_field_count"] = int(report.get("nul_field_count", 0)) + 1
    if len(report.setdefault("nul_examples", [])) < 20:
        report["nul_examples"].append(
            {
                "path": str(path),
                "row": row_index,
                "field": field,
                "nul_bytes": count,
                "sample_id": "" if field == "sample_id" else None,
            }
        )


def _sanitize_nul_row(
    row: dict[str, Any],
    *,
    path: Path,
    row_index: int,
    nul_policy: str,
    repair_report: dict[str, Any] | None,
) -> dict[str, Any]:
    if nul_policy not in {"fail", "remove"}:
        raise ValueError("nul_policy must be 'fail' or 'remove'")

    has_nul = False
    sanitized: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, str) and "\x00" in value:
            has_nul = True
            if nul_policy == "fail":
                raise ValueError(f"row {row_index}: field {key!r} contains NUL byte")
            _record_nul_repair(
                repair_report,
                path=path,
                row_index=row_index,
                field=str(key),
                value=value,
            )
            sanitized[key] = value.replace("\x00", "")
        else:
            sanitized[key] = value

    if has_nul and repair_report is not None:
        repair_report["nul_record_count"] = int(repair_report.get("nul_record_count", 0)) + 1
    return sanitized


def _load_jsonl(
    path: Path,
    *,
    nul_policy: str = "fail",
    repair_report: dict[str, Any] | None = None,
) -> list[DetectorRecord]:
    rows: list[DetectorRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                row = _sanitize_nul_row(
                    row,
                    path=path,
                    row_index=line_no,
                    nul_policy=nul_policy,
                    repair_report=repair_report,
                )
                rows.append(record_from_mapping(row, line_no))
            except Exception as exc:  # noqa: BLE001 - keep dataset diagnostics explicit.
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return rows


def load_records(
    path: str | Path,
    *,
    nul_policy: str = "fail",
    repair_report: dict[str, Any] | None = None,
) -> list[DetectorRecord]:
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(src)
    if repair_report is not None:
        repair_report["nul_policy"] = nul_policy

    if src.suffix.lower() == ".jsonl":
        records = _load_jsonl(src, nul_policy=nul_policy, repair_report=repair_report)
    elif src.suffix.lower() == ".json":
        data = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of records")
        records = []
        for idx, row in enumerate(data, start=1):
            try:
                row = _sanitize_nul_row(
                    row,
                    path=src,
                    row_index=idx,
                    nul_policy=nul_policy,
                    repair_report=repair_report,
                )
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
                    row = _sanitize_nul_row(
                        row,
                        path=src,
                        row_index=idx,
                        nul_policy=nul_policy,
                        repair_report=repair_report,
                    )
                    records.append(record_from_mapping(row, idx))
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"{src}:row {idx}: {exc}") from exc
    else:
        raise ValueError(f"Unsupported dataset format: {src.suffix}. Use .jsonl, .json, or .csv")

    if not records:
        raise ValueError(f"{src}: dataset is empty")
    return records


def load_records_many(
    paths: Iterable[str | Path],
    *,
    nul_policy: str = "fail",
    repair_report: dict[str, Any] | None = None,
) -> list[DetectorRecord]:
    records: list[DetectorRecord] = []
    for path in paths:
        records.extend(load_records(path, nul_policy=nul_policy, repair_report=repair_report))
    if not records:
        raise ValueError("No records loaded")
    return records


def write_jsonl(records: Iterable[DetectorRecord], path: str | Path) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")


def write_csv(records: Iterable[DetectorRecord], path: str | Path) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "text", "label", "attack_type", "source", "group_id"]
    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({name: getattr(record, name) for name in fieldnames})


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


def clean_exact_duplicate_texts(
    records: list[DetectorRecord],
    *,
    conflict_policy: str = "drop_all",
    duplicate_policy: str = "keep_first",
) -> tuple[list[DetectorRecord], dict[str, Any]]:
    if conflict_policy not in {"drop_all", "fail"}:
        raise ValueError("conflict_policy must be 'drop_all' or 'fail'")
    if duplicate_policy not in {"keep_first", "keep_all"}:
        raise ValueError("duplicate_policy must be 'keep_first' or 'keep_all'")

    text_groups: dict[str, list[DetectorRecord]] = defaultdict(list)
    for record in records:
        text_groups[stable_hash(record.text)].append(record)

    conflicting_hashes = {
        text_hash: group for text_hash, group in text_groups.items() if len({r.label for r in group}) > 1
    }
    if conflicting_hashes and conflict_policy == "fail":
        raise ValueError(
            "Found exact duplicate text with conflicting labels. "
            f"conflict_count={len(conflicting_hashes)}"
        )

    cleaned: list[DetectorRecord] = []
    dropped_conflict_records = 0
    dropped_duplicate_records = 0
    kept_duplicate_records = 0

    for text_hash, group in text_groups.items():
        if text_hash in conflicting_hashes:
            dropped_conflict_records += len(group)
            continue
        if len(group) == 1 or duplicate_policy == "keep_all":
            cleaned.extend(group)
            if len(group) > 1:
                kept_duplicate_records += len(group)
            continue
        cleaned.append(group[0])
        dropped_duplicate_records += len(group) - 1

    report = {
        "input_records": len(records),
        "output_records_before_sample_id_fix": len(cleaned),
        "unique_text_hashes": len(text_groups),
        "duplicate_text_hash_count": sum(1 for group in text_groups.values() if len(group) > 1),
        "conflicting_text_hash_count": len(conflicting_hashes),
        "dropped_conflict_records": dropped_conflict_records,
        "dropped_duplicate_records": dropped_duplicate_records,
        "kept_duplicate_records": kept_duplicate_records,
        "conflict_policy": conflict_policy,
        "duplicate_policy": duplicate_policy,
        "conflicting_text_examples": [
            {
                "hash": text_hash,
                "sample_ids": [r.sample_id for r in group[:8]],
                "labels": sorted({r.label for r in group}),
                "attack_types": sorted({r.attack_type for r in group}),
            }
            for text_hash, group in list(conflicting_hashes.items())[:20]
        ],
    }
    return cleaned, report


def make_sample_ids_unique(records: list[DetectorRecord]) -> tuple[list[DetectorRecord], dict[str, Any]]:
    seen: Counter[str] = Counter()
    output: list[DetectorRecord] = []
    renamed: list[dict[str, str]] = []

    for record in records:
        seen[record.sample_id] += 1
        if seen[record.sample_id] == 1:
            output.append(record)
            continue
        new_id = f"{record.sample_id}__dup{seen[record.sample_id] - 1:04d}"
        output.append(replace(record, sample_id=new_id))
        if len(renamed) < 20:
            renamed.append({"old_sample_id": record.sample_id, "new_sample_id": new_id})

    duplicate_original_ids = sorted(sample_id for sample_id, count in seen.items() if count > 1)
    report = {
        "duplicate_sample_id_count": len(duplicate_original_ids),
        "renamed_record_count": sum(count - 1 for count in seen.values() if count > 1),
        "duplicate_sample_id_examples": duplicate_original_ids[:20],
        "renamed_examples": renamed,
    }
    return output, report


def _safe_stratify(labels: list[int]) -> list[int] | None:
    counts = Counter(labels)
    if len(counts) < 2 or min(counts.values()) < 2:
        return None
    return labels


def _leakage_safe_units(records: list[DetectorRecord]) -> tuple[list[int], list[int], list[int]]:
    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    first_by_group: dict[str, int] = {}
    first_by_text_hash: dict[str, int] = {}
    for idx, record in enumerate(records):
        if record.group_id in first_by_group:
            union(idx, first_by_group[record.group_id])
        else:
            first_by_group[record.group_id] = idx

        text_hash = stable_hash(record.text)
        if text_hash in first_by_text_hash:
            union(idx, first_by_text_hash[text_hash])
        else:
            first_by_text_hash[text_hash] = idx

    root_to_unit: dict[int, int] = {}
    record_units: list[int] = []
    unit_labels: dict[int, int] = {}
    for idx, record in enumerate(records):
        root = find(idx)
        if root not in root_to_unit:
            root_to_unit[root] = len(root_to_unit)
        unit = root_to_unit[root]
        record_units.append(unit)
        unit_labels[unit] = max(unit_labels.get(unit, 0), record.label)

    units = sorted(unit_labels)
    labels = [unit_labels[unit] for unit in units]
    return units, labels, record_units



def _unit_infos(records: list[DetectorRecord], record_units: list[int]) -> list[dict[str, Any]]:
    grouped: dict[int, list[DetectorRecord]] = defaultdict(list)
    for record, unit in zip(records, record_units):
        grouped[unit].append(record)

    infos: list[dict[str, Any]] = []
    for unit, unit_records in grouped.items():
        attack_counts = Counter(r.attack_type for r in unit_records)
        label_counts = Counter(r.label for r in unit_records)
        dominant_attack = max(sorted(attack_counts), key=lambda name: attack_counts[name])
        infos.append(
            {
                "unit": unit,
                "records": unit_records,
                "count": len(unit_records),
                "attack_counts": attack_counts,
                "label_counts": label_counts,
                "dominant_attack": dominant_attack,
            }
        )
    return infos


def _required_attack_types(unit_infos: list[dict[str, Any]]) -> set[str]:
    unit_presence: dict[str, int] = defaultdict(int)
    for info in unit_infos:
        for attack_type, count in info["attack_counts"].items():
            if count > 0:
                unit_presence[attack_type] += 1
    return {attack_type for attack_type, count in unit_presence.items() if count >= len(SPLITS)}


def _split_has_required_attack_types(
    splits: dict[str, list[DetectorRecord]],
    required_attack_types: set[str],
) -> bool:
    for split in SPLITS:
        present = {record.attack_type for record in splits[split]}
        if not required_attack_types.issubset(present):
            return False
    return True


def _balanced_split_score(
    split_counts: dict[str, int],
    split_attack_counts: dict[str, Counter[str]],
    split_label_counts: dict[str, Counter[int]],
    *,
    target_counts: dict[str, float],
    target_attack_counts: dict[str, dict[str, float]],
    target_label_counts: dict[str, dict[int, float]],
    total_records: int,
    total_attack_counts: Counter[str],
    total_label_counts: Counter[int],
) -> float:
    score = 0.0
    for split in SPLITS:
        score += 2.0 * abs(split_counts[split] - target_counts[split]) / max(1, total_records)
        over = max(0.0, split_counts[split] - target_counts[split]) / max(1, total_records)
        score += 8.0 * over * over

        for attack_type, total in total_attack_counts.items():
            got = split_attack_counts[split].get(attack_type, 0)
            want = target_attack_counts[split][attack_type]
            score += 4.0 * abs(got - want) / max(1, total)

        for label, total in total_label_counts.items():
            got = split_label_counts[split].get(label, 0)
            want = target_label_counts[split][label]
            score += 1.5 * abs(got - want) / max(1, total)
    return score


def _assign_units_balanced(
    records: list[DetectorRecord],
    record_units: list[int],
    *,
    validation_size: float,
    test_size: float,
    random_state: int,
) -> dict[int, str]:
    ratios = {
        "train": 1.0 - validation_size - test_size,
        "validation": validation_size,
        "test": test_size,
    }
    total_records = len(records)
    total_attack_counts = Counter(r.attack_type for r in records)
    total_label_counts = Counter(r.label for r in records)
    target_counts = {split: total_records * ratio for split, ratio in ratios.items()}
    target_attack_counts = {
        split: {attack_type: count * ratios[split] for attack_type, count in total_attack_counts.items()}
        for split in SPLITS
    }
    target_label_counts = {
        split: {label: count * ratios[split] for label, count in total_label_counts.items()}
        for split in SPLITS
    }

    infos = _unit_infos(records, record_units)
    required_attacks = _required_attack_types(infos)
    attack_rarity = {
        attack_type: total_records / max(1, count)
        for attack_type, count in total_attack_counts.items()
    }

    best_assignment: dict[int, str] | None = None
    best_score = float("inf")
    last_error: Exception | None = None

    for attempt in range(200):
        rng = random.Random(random_state + attempt)
        ordered = infos[:]
        rng.shuffle(ordered)
        ordered.sort(
            key=lambda info: (
                attack_rarity.get(info["dominant_attack"], 1.0),
                info["count"],
            ),
            reverse=True,
        )

        split_counts = {split: 0 for split in SPLITS}
        split_attack_counts = {split: Counter() for split in SPLITS}
        split_label_counts = {split: Counter() for split in SPLITS}
        assignment: dict[int, str] = {}

        for info in ordered:
            candidate_scores: list[tuple[float, float, str]] = []
            for split in SPLITS:
                split_counts[split] += info["count"]
                split_attack_counts[split].update(info["attack_counts"])
                split_label_counts[split].update(info["label_counts"])
                score = _balanced_split_score(
                    split_counts,
                    split_attack_counts,
                    split_label_counts,
                    target_counts=target_counts,
                    target_attack_counts=target_attack_counts,
                    target_label_counts=target_label_counts,
                    total_records=total_records,
                    total_attack_counts=total_attack_counts,
                    total_label_counts=total_label_counts,
                )
                fill_ratio = split_counts[split] / max(1.0, target_counts[split])
                candidate_scores.append((score, fill_ratio, split))
                split_counts[split] -= info["count"]
                split_attack_counts[split].subtract(info["attack_counts"])
                split_label_counts[split].subtract(info["label_counts"])

            _, _, chosen = min(candidate_scores, key=lambda item: (item[0], item[1]))
            assignment[info["unit"]] = chosen
            split_counts[chosen] += info["count"]
            split_attack_counts[chosen].update(info["attack_counts"])
            split_label_counts[chosen].update(info["label_counts"])

        result = {split: [] for split in SPLITS}
        for info in infos:
            result[assignment[info["unit"]]].extend(info["records"])

        try:
            validate_splits_for_training(result)
            if not _split_has_required_attack_types(result, required_attacks):
                raise ValueError(
                    "balanced split is missing required attack types: "
                    + ", ".join(sorted(required_attacks))
                )
            final_score = _balanced_split_score(
                split_counts,
                split_attack_counts,
                split_label_counts,
                target_counts=target_counts,
                target_attack_counts=target_attack_counts,
                target_label_counts=target_label_counts,
                total_records=total_records,
                total_attack_counts=total_attack_counts,
                total_label_counts=total_label_counts,
            )
            if final_score < best_score:
                best_score = final_score
                best_assignment = assignment
        except ValueError as exc:
            last_error = exc

    if best_assignment is None:
        raise ValueError(
            "Could not create an attack-type-aware leakage-safe split after 200 attempts. "
            "Some attack types may have too few leakage-safe units for train/validation/test."
        ) from last_error
    return best_assignment

def _split_groups(
    groups: list[int],
    labels: list[int],
    *,
    test_size: float,
    random_state: int,
    split_name: str,
) -> tuple[list[int], list[int]]:
    try:
        return train_test_split(
            groups,
            test_size=test_size,
            random_state=random_state,
            stratify=_safe_stratify(labels),
        )
    except ValueError as exc:
        raise ValueError(
            f"Cannot create {split_name} split. Add more leakage-safe units per class or adjust split sizes. "
            f"units={len(groups)}, label_counts={dict(Counter(labels))}, test_size={test_size}"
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

    units, _, record_units = _leakage_safe_units(records)
    if len(units) < 3:
        raise ValueError("At least three leakage-safe units are required for train/validation/test splitting")

    split_by_unit = _assign_units_balanced(
        records,
        record_units,
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
    )

    result = {split: [] for split in SPLITS}
    for record, unit in zip(records, record_units):
        result[split_by_unit[unit]].append(record)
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


def stage0_clean_and_split(
    input_paths: Iterable[str | Path],
    *,
    output_dir: str | Path,
    split_dir: str | Path,
    validation_size: float = 0.1,
    test_size: float = 0.2,
    random_state: int = 42,
    conflict_policy: str = "drop_all",
    duplicate_policy: str = "keep_first",
    nul_policy: str = "remove",
) -> dict[str, Any]:
    input_paths = list(input_paths)
    load_repair_report = new_load_repair_report()
    raw_records = load_records_many(
        input_paths,
        nul_policy=nul_policy,
        repair_report=load_repair_report,
    )
    raw_audit = audit_records(raw_records)

    cleaned_records, duplicate_report = clean_exact_duplicate_texts(
        raw_records,
        conflict_policy=conflict_policy,
        duplicate_policy=duplicate_policy,
    )
    cleaned_records, sample_id_report = make_sample_ids_unique(cleaned_records)
    cleaned_audit = audit_records(cleaned_records)
    if not cleaned_audit["passed"]:
        raise ValueError("Cleaned dataset audit failed: " + "; ".join(cleaned_audit["blocking_issues"]))

    splits = split_records(
        cleaned_records,
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
    )
    leakage = leakage_report(splits)
    if not leakage["passed"]:
        raise ValueError("Leakage-safe split failed after cleaning")

    output_root = Path(output_dir)
    split_root = Path(split_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(cleaned_records, output_root / "clean_combined.csv")
    write_jsonl(cleaned_records, output_root / "clean_combined.jsonl")
    write_split_dir(splits, split_root)

    report = {
        "stage": "stage0_dataset_cleaning",
        "inputs": [str(path) for path in input_paths],
        "output_dir": str(output_root),
        "split_dir": str(split_root),
        "load_repair": load_repair_report,
        "raw_audit": raw_audit,
        "duplicate_cleaning": duplicate_report,
        "sample_id_fix": sample_id_report,
        "cleaned_audit": cleaned_audit,
        "leakage_report": leakage,
    }
    write_report(report, output_root / "stage0_report.json")
    write_report(cleaned_audit, output_root / "dataset_audit_report.json")
    write_report(leakage, output_root / "leakage_report.json")
    return report





