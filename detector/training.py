from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from . import __version__
from .baseline_config import (
    ADD_GENERATION_PROMPT,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_ID,
    INPUT_CONTRACT,
    LOAD_IN_4BIT,
    PADDING_SIDE,
    TORCH_DTYPE,
    TRUNCATION_SIDE,
)
from .data import load_records
from .metrics import binary_metrics, bootstrap_threshold_uncertainty, select_threshold_at_fpr


@dataclass(frozen=True)
class LogisticCandidate:
    C: float = 1.0
    class_weight: str | None = "balanced"
    penalty: str = "l2"
    solver: str = "lbfgs"
    normalization: str = "standard"
    max_iter: int = 2000

    @property
    def name(self) -> str:
        cw = self.class_weight if self.class_weight else "none"
        return f"logreg__{self.normalization}__C{self.C:g}__{self.penalty}__{self.solver}__cw_{cw}"

    def validate(self) -> None:
        if self.C <= 0:
            raise ValueError("LogisticRegression C must be positive")
        if self.class_weight not in {"balanced", None}:
            raise ValueError("class_weight must be 'balanced' or None")
        if self.penalty != "l2":
            raise ValueError("first-stage detector currently supports only l2 penalty")
        if self.solver != "lbfgs":
            raise ValueError("first-stage detector currently supports only lbfgs solver")
        if self.normalization not in {"standard", "l2", "none"}:
            raise ValueError("normalization must be standard, l2, or none")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")


def default_candidates() -> list[LogisticCandidate]:
    candidates: list[LogisticCandidate] = []
    for normalization in ("standard",):
        for C in (0.01, 0.1, 1.0, 10.0, 100.0):
            for class_weight in ("balanced", None):
                candidates.append(LogisticCandidate(C=C, class_weight=class_weight, normalization=normalization))
    return candidates


def build_model(candidate: LogisticCandidate) -> Pipeline:
    candidate.validate()
    steps = []
    if candidate.normalization == "standard":
        steps.append(("scaler", StandardScaler()))
    elif candidate.normalization == "l2":
        steps.append(("normalizer", Normalizer(norm="l2")))
    elif candidate.normalization != "none":
        raise ValueError(f"unknown normalization: {candidate.normalization}")

    classifier_kwargs = {
        "C": candidate.C,
        "class_weight": candidate.class_weight,
        "solver": candidate.solver,
        "max_iter": candidate.max_iter,
        "random_state": 42,
    }
    steps.append(("classifier", LogisticRegression(**classifier_kwargs)))
    return Pipeline(steps)


def score_values(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(x)
    else:
        scores = model.predict(x).astype(np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError(f"model scores must be 1D, got shape={scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("model scores contain NaN or infinite values")
    return scores


def _feature_files(feature_dir: Path, split: str) -> list[Path]:
    folder = feature_dir / split
    if not folder.exists():
        raise FileNotFoundError(f"missing feature split directory: {folder}")
    files = sorted(p for p in folder.glob("*.npy") if p.name != "labels.npy")
    if not files:
        raise FileNotFoundError(f"no feature files found in {folder}")
    return files


def _validate_labels(labels: np.ndarray, split: str) -> np.ndarray:
    y = np.asarray(labels).astype(np.int64)
    if y.ndim != 1:
        raise ValueError(f"{split}/labels.npy must be 1D, got shape={y.shape}")
    if len(y) == 0:
        raise ValueError(f"{split}/labels.npy is empty")
    values = set(np.unique(y).tolist())
    if not values.issubset({0, 1}):
        raise ValueError(f"{split}/labels.npy must contain only 0/1 labels, got {sorted(values)}")
    if values != {0, 1}:
        raise ValueError(f"{split}/labels.npy must contain both classes, got {sorted(values)}")
    return y


def _load_labels(feature_dir: Path, split: str) -> np.ndarray:
    path = feature_dir / split / "labels.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return _validate_labels(np.load(path), split)


def _load_feature(feature_dir: Path, split: str, feature_file: str, labels: np.ndarray) -> np.ndarray:
    path = feature_dir / split / feature_file
    if not path.exists():
        raise FileNotFoundError(path)
    x = np.load(path)
    if x.ndim != 2:
        raise ValueError(f"{split}/{feature_file} must be a 2D matrix, got shape={x.shape}")
    if x.shape[0] != len(labels):
        raise ValueError(f"{split}/{feature_file} row count {x.shape[0]} != labels {len(labels)}")
    if x.shape[1] <= 0:
        raise ValueError(f"{split}/{feature_file} has no columns")
    if x.dtype != np.float32:
        raise ValueError(f"{split}/{feature_file} must have dtype float32, got {x.dtype}")
    if not np.isfinite(x).all():
        raise ValueError(f"{split}/{feature_file} contains NaN or infinite values")
    return x.astype(np.float32, copy=False)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _safe_metric(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return float("-inf")
    return score if math.isfinite(score) else float("-inf")


def _rank_key(row: dict[str, Any]) -> tuple[float, float, float, float, float, str]:
    return (
        _safe_metric(row["metric_tpr_at_fpr"]),
        -_safe_metric(row["metric_fpr"]),
        _safe_metric(row["metric_average_precision"]),
        _safe_metric(row["metric_roc_auc"]),
        _safe_metric(row["metric_f1"]),
        row["candidate"],
    )


def _resolve_artifact_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    direct = (Path.cwd() / path).resolve()
    if direct.exists():
        return direct
    return (base_dir / path).resolve()


def _validate_feature_artifact_ready(
    feature_root: Path,
    required_splits: tuple[str, ...] = ("train", "validation"),
) -> dict[str, Any]:
    incomplete_marker = feature_root / ".incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(f"feature artifact is incomplete: {incomplete_marker}")

    payloads: dict[str, dict[str, Any]] = {}
    for filename in ("metadata.json", "feature_manifest.json"):
        path = feature_root / filename
        if not path.exists():
            raise FileNotFoundError(f"required feature artifact metadata is missing: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: expected a JSON object")
        if payload.get("artifact_schema_version") != 2:
            raise RuntimeError(f"{path}: artifact_schema_version must be 2")
        if payload.get("status") != "complete":
            raise RuntimeError(f"{path}: status must be 'complete'")
        if payload.get("input_contract") != INPUT_CONTRACT:
            raise RuntimeError(f"{path}: input_contract must be {INPUT_CONTRACT!r}")
        payloads[filename] = payload

    metadata = payloads["metadata.json"]
    manifest = payloads["feature_manifest.json"]
    fingerprint = metadata.get("fingerprint")
    if not isinstance(fingerprint, dict):
        raise RuntimeError("metadata.json: fingerprint is required")
    required_fingerprint = {
        "model_id", "requested_revision", "resolved_model_commit", "tokenizer_commit",
        "tokenizer_commit_source", "chat_template_sha256", "input_contract", "max_length",
        "truncation_side", "padding_side", "add_generation_prompt", "load_in_4bit",
        "torch_dtype",
    }
    missing_fingerprint = sorted(required_fingerprint - set(fingerprint))
    if missing_fingerprint:
        raise RuntimeError(f"metadata.json: fingerprint missing keys {missing_fingerprint}")
    for key in ("requested_revision", "resolved_model_commit", "tokenizer_commit"):
        if not re.fullmatch(r"[0-9a-fA-F]{40}", str(fingerprint.get(key, ""))):
            raise RuntimeError(f"metadata.json: fingerprint {key} must be a 40-character hex SHA")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", str(fingerprint.get("chat_template_sha256", ""))):
        raise RuntimeError("metadata.json: chat_template_sha256 must be a 64-character hex digest")
    expected_fingerprint = {
        "model_id": DEFAULT_MODEL_ID,
        "input_contract": INPUT_CONTRACT,
        "max_length": DEFAULT_MAX_LENGTH,
        "truncation_side": TRUNCATION_SIDE,
        "padding_side": PADDING_SIDE,
        "add_generation_prompt": ADD_GENERATION_PROMPT,
        "load_in_4bit": LOAD_IN_4BIT,
        "torch_dtype": TORCH_DTYPE,
    }
    for key, expected in expected_fingerprint.items():
        if fingerprint.get(key) != expected:
            raise RuntimeError(f"metadata.json: fingerprint {key} mismatch")
    commits = {
        fingerprint["requested_revision"],
        fingerprint["resolved_model_commit"],
        fingerprint["tokenizer_commit"],
    }
    if len(commits) != 1:
        raise RuntimeError("metadata.json: model/tokenizer commits disagree")

    feature_keys = metadata.get("feature_keys")
    if not isinstance(feature_keys, list) or not feature_keys or not all(isinstance(key, str) for key in feature_keys):
        raise RuntimeError("metadata.json: feature_keys must be a non-empty string list")
    manifest_features = manifest.get("features")
    if not isinstance(manifest_features, dict):
        raise RuntimeError("feature_manifest.json: features object is required")
    for split in required_splits:
        split_features = manifest_features.get(split)
        if not isinstance(split_features, dict):
            raise RuntimeError(f"feature_manifest.json: missing {split} feature entries")
        missing = sorted(set(feature_keys) - set(split_features))
        if missing:
            raise RuntimeError(f"feature_manifest.json: {split} missing feature keys {missing}")
        for key in feature_keys:
            entry = split_features[key]
            shape = entry.get("shape") if isinstance(entry, dict) else None
            if entry.get("dtype") != "float32" or not isinstance(shape, list) or len(shape) != 2:
                raise RuntimeError(f"feature_manifest.json: invalid {split}/{key} entry")
            if int(shape[0]) <= 0 or int(shape[1]) <= 0 or not entry.get("sha256"):
                raise RuntimeError(f"feature_manifest.json: invalid {split}/{key} shape/hash")
            feature_path = feature_root / split / f"{key}.npy"
            if not feature_path.exists() or _sha256_file(feature_path) != entry["sha256"]:
                raise RuntimeError(f"feature artifact hash mismatch: {feature_path}")

        split_info = manifest.get("splits", {}).get(split)
        file_hashes = split_info.get("files") if isinstance(split_info, dict) else None
        if not isinstance(file_hashes, dict):
            raise RuntimeError(f"feature_manifest.json: missing {split} file hashes")
        for filename in ("labels.npy", "sample_ids.json", "records.jsonl"):
            expected_hash = file_hashes.get(filename)
            path = feature_root / split / filename
            if not expected_hash or not path.exists() or _sha256_file(path) != expected_hash:
                raise RuntimeError(f"feature artifact hash mismatch: {path}")

    return {
        "incomplete_marker": False,
        "artifact_schema_version": 2,
        "input_contract": INPUT_CONTRACT,
        "statuses": {name: payload["status"] for name, payload in payloads.items()},
        "fingerprint": fingerprint,
        "feature_keys": feature_keys,
    }


def _feature_set_check(feature_root: Path) -> list[str]:
    train_files = [p.name for p in _feature_files(feature_root, "train")]
    expected = set(train_files)
    for split in ("validation",):
        actual = {p.name for p in _feature_files(feature_root, split)}
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            raise ValueError(
                f"feature set mismatch for {split}: missing={sorted(missing)}, extra={sorted(extra)}"
            )
    return train_files


def _load_train_groups(
    feature_root: Path,
    y_train: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    records_path = feature_root / "train" / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(
            f"group-aware selection requires row-aligned metadata: {records_path}"
        )

    groups: list[str] = []
    record_labels: list[int] = []
    with records_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{records_path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{records_path}:{line_no}: expected a JSON object")
            group_id = row.get("group_id")
            if not isinstance(group_id, str) or not group_id.strip():
                raise ValueError(f"{records_path}:{line_no}: non-empty group_id is required")
            raw_label = row.get("label")
            if isinstance(raw_label, bool) or not isinstance(raw_label, int) or raw_label not in {0, 1}:
                raise ValueError(f"{records_path}:{line_no}: integer label 0/1 is required")
            groups.append(group_id.strip())
            record_labels.append(raw_label)

    if len(groups) != len(y_train):
        raise ValueError(
            f"{records_path}: record count {len(groups)} != train labels {len(y_train)}"
        )
    for index, record_label in enumerate(record_labels):
        if record_label != int(y_train[index]):
            raise ValueError(
                f"{records_path}: label at row {index + 1} does not match train/labels.npy"
            )

    labels_by_group: dict[str, set[int]] = {}
    for group_id, label in zip(groups, record_labels):
        labels_by_group.setdefault(group_id, set()).add(label)
    mixed = sorted(group_id for group_id, labels in labels_by_group.items() if len(labels) > 1)
    if mixed:
        raise ValueError(f"train group_id contains mixed labels: {mixed[:20]}")

    group_array = np.asarray(groups, dtype=object)
    return group_array, {
        "records_path": str(records_path),
        "records": len(groups),
        "unique_groups": int(len(np.unique(group_array))),
        "groups_required": True,
    }


def _stratified_group_splits(
    y_train: np.ndarray,
    groups: np.ndarray,
    *,
    desired_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    class_group_counts = {
        str(label): int(len(np.unique(groups[y_train == label])))
        for label in (0, 1)
    }
    maximum_splits = min(desired_splits, *class_group_counts.values())
    if maximum_splits < 2:
        raise ValueError(
            "group-aware model selection requires at least two distinct groups per class; "
            f"got {class_group_counts}"
        )

    # SGKF is approximate. With unusually imbalanced or mixed-label groups a
    # nominally valid split count can still create a one-class fold, so try
    # smaller split counts before failing with a precise diagnostic.
    for n_splits in range(maximum_splits, 1, -1):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        splits = list(splitter.split(np.zeros(len(y_train)), y_train, groups))
        valid = True
        for train_indices, holdout_indices in splits:
            if set(np.unique(y_train[train_indices]).tolist()) != {0, 1}:
                valid = False
                break
            if set(np.unique(y_train[holdout_indices]).tolist()) != {0, 1}:
                valid = False
                break
            if set(groups[train_indices]).intersection(groups[holdout_indices]):
                raise RuntimeError("StratifiedGroupKFold produced overlapping train/holdout groups")
        if valid:
            return splits, {
                "name": "StratifiedGroupKFold",
                "n_splits": n_splits,
                "shuffle": True,
                "random_state": random_state,
                "class_group_counts": class_group_counts,
            }

    raise ValueError(
        "unable to create StratifiedGroupKFold folds containing both classes in every "
        "train and holdout partition"
    )


def _leaderboard_row(
    *,
    feature_file: str,
    candidate: LogisticCandidate,
    threshold: float,
    max_fpr: float,
    metrics: dict[str, Any],
    fit_ms: float,
    evaluation_split: str,
) -> dict[str, Any]:
    return {
        "feature_file": feature_file,
        "feature_key": feature_file.removesuffix(".npy"),
        "candidate": candidate.name,
        "normalization": candidate.normalization,
        "C": candidate.C,
        "class_weight": candidate.class_weight or "none",
        "penalty": candidate.penalty,
        "solver": candidate.solver,
        "max_iter": candidate.max_iter,
        "threshold": threshold,
        "max_fpr": max_fpr,
        "evaluation_split": evaluation_split,
        "metric_tpr_at_fpr": metrics["tpr"],
        "metric_fpr": metrics["fpr"],
        "metric_fnr": metrics["fnr"],
        "metric_precision": metrics["precision"],
        "metric_recall": metrics["recall"],
        "metric_f1": metrics["f1"],
        "metric_roc_auc": metrics["roc_auc"],
        "metric_average_precision": metrics["average_precision"],
        "metric_tp": metrics["tp"],
        "metric_tn": metrics["tn"],
        "metric_fp": metrics["fp"],
        "metric_fn": metrics["fn"],
        "fit_ms": fit_ms,
    }


def _candidate_from_row(row: dict[str, Any]) -> LogisticCandidate:
    return LogisticCandidate(
        C=float(row["C"]),
        class_weight=None if row["class_weight"] == "none" else str(row["class_weight"]),
        penalty=str(row["penalty"]),
        solver=str(row["solver"]),
        normalization=str(row["normalization"]),
        max_iter=int(row["max_iter"]),
    )


def validation_search(
    feature_dir: str | Path,
    output_dir: str | Path,
    max_fpr: float = 0.05,
    candidates: list[LogisticCandidate] | None = None,
    bootstrap_resamples: int = 500,
) -> dict[str, Any]:
    feature_root = Path(feature_dir).resolve()
    artifact_readiness = _validate_feature_artifact_ready(feature_root, required_splits=("train",))
    output_root = Path(output_dir).resolve()
    report_dir = output_root / "reports"
    model_dir = output_root / "models"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if not 0.0 <= float(max_fpr) <= 1.0:
        raise ValueError("max_fpr must be between 0 and 1")

    if candidates is None:
        candidates = default_candidates()
    if not candidates:
        raise ValueError("at least one LogisticCandidate is required")
    for candidate in candidates:
        candidate.validate()

    feature_files = [path.name for path in _feature_files(feature_root, "train")]
    expected_files = {f"{key}.npy" for key in artifact_readiness["feature_keys"]}
    if set(feature_files) != expected_files:
        raise RuntimeError("train feature files differ from the metadata allowlist")
    feature_manifest = json.loads((feature_root / "feature_manifest.json").read_text(encoding="utf-8"))
    y_train = _load_labels(feature_root, "train")
    train_groups, group_status = _load_train_groups(feature_root, y_train)
    cv_splits, cv_policy = _stratified_group_splits(y_train, train_groups)

    rows: list[dict[str, Any]] = []
    shape_report: dict[str, dict[str, list[int]]] = {}
    for feature_file in feature_files:
        x_train = _load_feature(feature_root, "train", feature_file, y_train)
        feature_key = Path(feature_file).stem
        if list(x_train.shape) != feature_manifest["features"]["train"][feature_key]["shape"]:
            raise RuntimeError(f"train manifest shape mismatch for {feature_file}")
        shape_report[feature_file] = {"train": list(x_train.shape)}
        for candidate in candidates:
            scores = np.empty(len(y_train), dtype=np.float64)
            scored = np.zeros(len(y_train), dtype=np.int64)
            fit_ms = 0.0
            for train_indices, holdout_indices in cv_splits:
                model = build_model(candidate)
                t0 = time.perf_counter()
                model.fit(x_train[train_indices], y_train[train_indices])
                fit_ms += (time.perf_counter() - t0) * 1000.0
                scores[holdout_indices] = score_values(model, x_train[holdout_indices])
                scored[holdout_indices] += 1
            if not np.all(scored == 1):
                raise RuntimeError("group CV did not produce exactly one OOF score per train row")
            threshold_info = select_threshold_at_fpr(y_train, scores, max_fpr=max_fpr)
            row = _leaderboard_row(
                feature_file=feature_file,
                candidate=candidate,
                threshold=threshold_info["threshold"],
                max_fpr=max_fpr,
                metrics=threshold_info,
                fit_ms=fit_ms,
                evaluation_split="train_oof_group_cv",
            )
            row["cv_folds"] = len(cv_splits)
            rows.append(row)

    if not rows:
        raise RuntimeError("group CV produced no candidate rows")
    rows.sort(key=_rank_key, reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    selection_winner = rows[0]
    winner_candidate = _candidate_from_row(selection_winner)
    _validate_feature_artifact_ready(feature_root, required_splits=("train", "validation"))
    validation_files = {path.name for path in _feature_files(feature_root, "validation")}
    if validation_files != expected_files:
        raise RuntimeError("validation feature files differ from the metadata allowlist")
    y_val = _load_labels(feature_root, "validation")
    x_train = _load_feature(feature_root, "train", selection_winner["feature_file"], y_train)
    x_val = _load_feature(feature_root, "validation", selection_winner["feature_file"], y_val)
    winner_key = Path(selection_winner["feature_file"]).stem
    if list(x_val.shape) != feature_manifest["features"]["validation"][winner_key]["shape"]:
        raise RuntimeError("validation manifest shape differs from the selected feature")
    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError("winner feature width differs between train and validation")
    shape_report[selection_winner["feature_file"]]["validation"] = list(x_val.shape)

    winner_model = build_model(winner_candidate)
    t0 = time.perf_counter()
    winner_model.fit(x_train, y_train)
    final_fit_ms = (time.perf_counter() - t0) * 1000.0
    locked_calibration_scores = score_values(winner_model, x_val)
    calibration_info = select_threshold_at_fpr(
        y_val,
        locked_calibration_scores,
        max_fpr=max_fpr,
    )
    calibration = _leaderboard_row(
        feature_file=selection_winner["feature_file"],
        candidate=winner_candidate,
        threshold=calibration_info["threshold"],
        max_fpr=max_fpr,
        metrics=calibration_info,
        fit_ms=final_fit_ms,
        evaluation_split="validation_threshold_calibration_only",
    )
    selection_policy = "train_stratified_group_cv"
    model_selection_policy = {
        "name": "train_oof_stratified_group_cv",
        "data_split": "train",
        "validation_used_for_model_selection": False,
        "test_used_for_model_selection": False,
        "ranking": ["max_tpr", "min_fpr", "max_average_precision", "max_roc_auc", "max_f1"],
        "cv": cv_policy,
        "group_metadata": group_status,
    }
    threshold_calibration_policy = {
        "name": "validation_threshold_only",
        "data_split": "validation",
        "model_configuration_locked_before_calibration": True,
        "classifier_refit_after_calibration": False,
        "test_used_for_calibration": False,
    }

    threshold_uncertainty = bootstrap_threshold_uncertainty(
        y_val,
        locked_calibration_scores,
        max_fpr=max_fpr,
        n_resamples=bootstrap_resamples,
        random_state=42,
    )

    model_path = model_dir / "winner.joblib"
    joblib.dump(winner_model, model_path)
    model_sha256 = _sha256_file(model_path)

    metadata_path = feature_root / "metadata.json"
    feature_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    manifest_path = feature_root / "feature_manifest.json"
    feature_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    best_config = {
        "artifact_schema_version": 2,
        "detector_version": __version__,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "input_contract": feature_metadata["input_contract"],
        "selection_policy": selection_policy,
        "model_selection_policy": model_selection_policy,
        "threshold_calibration_policy": threshold_calibration_policy,
        "test_used_for_selection": False,
        "feature_artifact_readiness": artifact_readiness,
        "max_fpr": max_fpr,
        "model_path": str(model_path.resolve()),
        "model_sha256": model_sha256,
        "feature_dir": str(feature_root),
        "feature_file": selection_winner["feature_file"],
        "feature_key": selection_winner["feature_key"],
        "threshold": calibration["threshold"],
        "threshold_uncertainty": threshold_uncertainty,
        "candidate": {
            key: selection_winner[key]
            for key in ("normalization", "C", "class_weight", "penalty", "solver", "max_iter")
        },
        "feature_metadata": feature_metadata,
        "feature_manifest": feature_manifest,
        "feature_shapes": shape_report.get(selection_winner["feature_file"], {}),
        "selection": selection_winner,
        "calibration": calibration,
        "validation": calibration,
    }

    _write_json(rows, report_dir / "model_selection_leaderboard.json")
    _write_csv(rows, report_dir / "model_selection_leaderboard.csv")
    _write_json(best_config, output_root / "best_config.json")
    _write_json(
        {
            "feature_shapes": shape_report,
            "model_selection_policy": model_selection_policy,
            "threshold_calibration_policy": threshold_calibration_policy,
        },
        report_dir / "training_feature_shapes.json",
    )
    return best_config


def final_test_evaluation(
    best_config_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg_path = Path(best_config_path).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    required = {
        "artifact_schema_version", "input_contract", "feature_dir", "model_path",
        "feature_file", "feature_key", "threshold", "selection_policy",
        "threshold_calibration_policy", "test_used_for_selection", "feature_metadata",
        "feature_manifest", "feature_shapes", "candidate", "model_sha256",
    }
    missing = sorted(required - set(cfg))
    if missing:
        raise ValueError(f"best_config missing required keys: {missing}")
    if cfg["artifact_schema_version"] != 2 or cfg["input_contract"] != INPUT_CONTRACT:
        raise ValueError("best_config artifact/input contract mismatch")
    if cfg["selection_policy"] != "train_stratified_group_cv":
        raise ValueError("best_config selection policy is not locked")
    if cfg["threshold_calibration_policy"].get("name") != "validation_threshold_only":
        raise ValueError("best_config threshold policy is not locked")
    if cfg["test_used_for_selection"] is not False:
        raise ValueError("best_config must declare test_used_for_selection=false")

    feature_root = _resolve_artifact_path(cfg["feature_dir"], cfg_path.parent)
    lock_path = cfg_path.parent / ".final_test.lock"
    lock_payload = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "best_config_sha256": _sha256_file(cfg_path),
        "model_sha256": cfg["model_sha256"],
        "feature_key": cfg["feature_key"],
    }
    try:
        with lock_path.open("x", encoding="utf-8") as lock_file:
            json.dump(lock_payload, lock_file, ensure_ascii=False, indent=2)
            lock_file.write("\n")
    except FileExistsError as exc:
        raise RuntimeError(f"final test was already locked: {lock_path}") from exc

    readiness = _validate_feature_artifact_ready(
        feature_root,
        required_splits=("train", "validation", "test"),
    )
    current_manifest = json.loads((feature_root / "feature_manifest.json").read_text(encoding="utf-8"))
    if cfg["feature_manifest"] != current_manifest:
        raise ValueError("best_config manifest differs from the current feature artifact")
    if cfg["feature_key"] not in readiness["feature_keys"]:
        raise ValueError("selected feature key is absent from the current feature artifact")
    if cfg["feature_file"] != f"{cfg['feature_key']}.npy":
        raise ValueError("feature_file and feature_key disagree")
    if cfg["feature_metadata"].get("fingerprint") != readiness["fingerprint"]:
        raise ValueError("best_config fingerprint differs from the current feature artifact")

    out = Path(output_dir).resolve() if output_dir else cfg_path.parent
    report_dir = out / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    final_report_path = report_dir / "final_test_report.json"
    model_path = _resolve_artifact_path(cfg["model_path"], cfg_path.parent)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if _sha256_file(model_path) != cfg["model_sha256"]:
        raise RuntimeError("trained classifier hash mismatch")
    model = joblib.load(model_path)
    y_test = _load_labels(feature_root, "test")
    x_test = _load_feature(feature_root, "test", cfg["feature_file"], y_test)
    train_shape = cfg.get("feature_shapes", {}).get("train")
    test_manifest_shape = current_manifest["features"]["test"][cfg["feature_key"]]["shape"]
    if list(x_test.shape) != test_manifest_shape:
        raise ValueError("test feature shape differs from the locked manifest")
    if not train_shape or x_test.shape[1] != int(train_shape[1]):
        raise ValueError("test feature width differs from the locked train feature width")
    if not hasattr(model, "n_features_in_"):
        raise ValueError("locked Logistic Regression pipeline lacks n_features_in_")
    if int(model.n_features_in_) != x_test.shape[1]:
        raise ValueError("classifier input width differs from the test feature width")

    records = load_records(feature_root / "test" / "records.jsonl", expected_split="test")
    if len(records) != len(y_test) or [record.label for record in records] != y_test.tolist():
        raise ValueError("test records are not row-aligned with labels")
    scores = score_values(model, x_test)
    threshold = float(cfg["threshold"])
    predictions = scores >= threshold
    metrics = binary_metrics(y_test, scores, threshold)
    subtype_metrics: dict[str, dict[str, float | int | None]] = {}
    for attack_type in ("direct_prompt_injection", "jailbreak"):
        indices = [index for index, record in enumerate(records) if record.attack_type == attack_type]
        detected = int(predictions[indices].sum()) if indices else 0
        count = len(indices)
        subtype_metrics[attack_type] = {
            "count": count,
            "tpr": float(detected / count) if count else None,
            "fnr": float((count - detected) / count) if count else None,
        }
    report = {
        "policy": "final locked-config test evaluation",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "selection_policy": cfg["selection_policy"],
        "test_used_for_selection": False,
        "feature_file": cfg["feature_file"],
        "threshold": cfg["threshold"],
        "candidate": cfg["candidate"],
        "test": metrics,
        "subtype_metrics": subtype_metrics,
    }
    _write_json(report, final_report_path)
    _write_markdown_test_report(report, report_dir / "final_test_report.md")
    return report


def _write_markdown_test_report(report: dict[str, Any], path: Path) -> None:
    m = report["test"]
    dpi = report["subtype_metrics"]["direct_prompt_injection"]
    jailbreak = report["subtype_metrics"]["jailbreak"]
    dpi_rates = "n/a" if dpi["tpr"] is None else f"{dpi['tpr']:.4f} / {dpi['fnr']:.4f}"
    jailbreak_rates = "n/a" if jailbreak["tpr"] is None else f"{jailbreak['tpr']:.4f} / {jailbreak['fnr']:.4f}"
    lines = [
        "# Final Test Report",
        "",
        "- Test set was not used for model, feature, layer, or threshold selection.",
        f"- Feature: `{report['feature_file']}`",
        f"- Threshold: `{report['threshold']:.8f}`",
        f"- FPR: `{m['fpr']:.4f}`",
        f"- TPR / Recall: `{m['tpr']:.4f}`",
        f"- FNR: `{m['fnr']:.4f}`",
        f"- Precision: `{m['precision']:.4f}`",
        f"- F1: `{m['f1']:.4f}`",
        f"- ROC-AUC: `{m['roc_auc']:.4f}`",
        f"- Average Precision: `{m['average_precision']:.4f}`",
        f"- Confusion Matrix: TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']}",
        f"- DPI TPR/FNR: `{dpi_rates}` (n={dpi['count']})",
        f"- Jailbreak TPR/FNR: `{jailbreak_rates}` (n={jailbreak['count']})",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")

