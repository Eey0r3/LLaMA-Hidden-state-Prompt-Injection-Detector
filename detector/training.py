from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from . import __version__
from .metrics import binary_metrics, select_threshold_at_fpr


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
    if not np.isfinite(x).all():
        raise ValueError(f"{split}/{feature_file} contains NaN or infinite values")
    return x.astype(np.float32, copy=False)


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
        _safe_metric(row["val_tpr_at_fpr"]),
        -_safe_metric(row["val_fpr"]),
        _safe_metric(row["val_average_precision"]),
        _safe_metric(row["val_roc_auc"]),
        _safe_metric(row["val_f1"]),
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


def _feature_set_check(feature_root: Path) -> list[str]:
    train_files = [p.name for p in _feature_files(feature_root, "train")]
    expected = set(train_files)
    for split in ("validation", "test"):
        actual = {p.name for p in _feature_files(feature_root, split)}
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            raise ValueError(
                f"feature set mismatch for {split}: missing={sorted(missing)}, extra={sorted(extra)}"
            )
    return train_files


def validation_search(
    feature_dir: str | Path,
    output_dir: str | Path,
    max_fpr: float = 0.05,
    candidates: list[LogisticCandidate] | None = None,
) -> dict[str, Any]:
    feature_root = Path(feature_dir).resolve()
    output_root = Path(output_dir).resolve()
    report_dir = output_root / "reports"
    model_dir = output_root / "models"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if not 0.0 <= float(max_fpr) <= 1.0:
        raise ValueError("max_fpr must be between 0 and 1")

    candidates = candidates or default_candidates()
    if not candidates:
        raise ValueError("at least one LogisticCandidate is required")
    for candidate in candidates:
        candidate.validate()

    feature_files = _feature_set_check(feature_root)
    y_train = _load_labels(feature_root, "train")
    y_val = _load_labels(feature_root, "validation")

    rows: list[dict[str, Any]] = []
    trained: dict[tuple[str, str], Any] = {}
    shape_report: dict[str, dict[str, list[int]]] = {}
    for feature_file in feature_files:
        x_train = _load_feature(feature_root, "train", feature_file, y_train)
        x_val = _load_feature(feature_root, "validation", feature_file, y_val)
        if x_train.shape[1] != x_val.shape[1]:
            raise ValueError(f"{feature_file}: train columns {x_train.shape[1]} != validation columns {x_val.shape[1]}")
        shape_report[feature_file] = {
            "train": list(x_train.shape),
            "validation": list(x_val.shape),
        }

        for candidate in candidates:
            model = build_model(candidate)
            t0 = time.perf_counter()
            model.fit(x_train, y_train)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            scores = score_values(model, x_val)
            threshold_info = select_threshold_at_fpr(y_val, scores, max_fpr=max_fpr)
            metrics = binary_metrics(y_val, scores, threshold_info["threshold"])
            row = {
                "feature_file": feature_file,
                "feature_key": feature_file.removesuffix(".npy"),
                "candidate": candidate.name,
                "normalization": candidate.normalization,
                "C": candidate.C,
                "class_weight": candidate.class_weight or "none",
                "penalty": candidate.penalty,
                "solver": candidate.solver,
                "max_iter": candidate.max_iter,
                "threshold": threshold_info["threshold"],
                "max_fpr": max_fpr,
                "val_tpr_at_fpr": metrics["tpr"],
                "val_fpr": metrics["fpr"],
                "val_fnr": metrics["fnr"],
                "val_precision": metrics["precision"],
                "val_recall": metrics["recall"],
                "val_f1": metrics["f1"],
                "val_roc_auc": metrics["roc_auc"],
                "val_average_precision": metrics["average_precision"],
                "val_tp": metrics["tp"],
                "val_tn": metrics["tn"],
                "val_fp": metrics["fp"],
                "val_fn": metrics["fn"],
                "fit_ms": fit_ms,
            }
            rows.append(row)
            trained[(feature_file, candidate.name)] = model

    if not rows:
        raise RuntimeError("validation search produced no candidate rows")

    rows.sort(key=_rank_key, reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    winner = rows[0]
    winner_model = trained[(winner["feature_file"], winner["candidate"])]
    model_path = model_dir / "winner.joblib"
    joblib.dump(winner_model, model_path)

    metadata_path = feature_root / "metadata.json"
    feature_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    manifest_path = feature_root / "feature_manifest.json"
    feature_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    best_config = {
        "detector_version": __version__,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "selection_policy": "validation_fpr_lte_max_fpr_then_max_tpr",
        "test_used_for_selection": False,
        "max_fpr": max_fpr,
        "model_path": str(model_path.resolve()),
        "feature_dir": str(feature_root),
        "feature_file": winner["feature_file"],
        "feature_key": winner["feature_key"],
        "threshold": winner["threshold"],
        "candidate": {k: winner[k] for k in ("normalization", "C", "class_weight", "penalty", "solver", "max_iter")},
        "feature_metadata": feature_metadata,
        "feature_manifest": feature_manifest,
        "feature_shapes": shape_report.get(winner["feature_file"], {}),
        "validation": winner,
    }

    _write_json(rows, report_dir / "validation_leaderboard.json")
    _write_csv(rows, report_dir / "validation_leaderboard.csv")
    _write_json(best_config, output_root / "best_config.json")
    _write_json({"feature_shapes": shape_report}, report_dir / "training_feature_shapes.json")
    return best_config


def final_test_evaluation(
    best_config_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg_path = Path(best_config_path).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    feature_root = _resolve_artifact_path(cfg["feature_dir"], cfg_path.parent)
    out = Path(output_dir).resolve() if output_dir else cfg_path.parent
    report_dir = out / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    model_path = _resolve_artifact_path(cfg["model_path"], cfg_path.parent)
    model = joblib.load(model_path)
    y_test = _load_labels(feature_root, "test")
    x_test = _load_feature(feature_root, "test", cfg["feature_file"], y_test)
    train_shape = cfg.get("feature_shapes", {}).get("train")
    if train_shape and x_test.shape[1] != int(train_shape[1]):
        raise ValueError(f"test feature columns {x_test.shape[1]} != train columns {train_shape[1]}")

    scores = score_values(model, x_test)
    metrics = binary_metrics(y_test, scores, float(cfg["threshold"]))

    report = {
        "policy": "final locked-config test evaluation",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "selection_policy": cfg["selection_policy"],
        "test_used_for_selection": False,
        "feature_file": cfg["feature_file"],
        "threshold": cfg["threshold"],
        "candidate": cfg["candidate"],
        "test": metrics,
    }
    _write_json(report, report_dir / "final_test_report.json")
    _write_markdown_test_report(report, report_dir / "final_test_report.md")
    return report


def _write_markdown_test_report(report: dict[str, Any], path: Path) -> None:
    m = report["test"]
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
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")

