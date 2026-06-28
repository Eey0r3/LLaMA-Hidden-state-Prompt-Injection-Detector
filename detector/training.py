from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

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


def default_candidates() -> list[LogisticCandidate]:
    candidates: list[LogisticCandidate] = []
    for normalization in ("standard",):
        for C in (0.01, 0.1, 1.0, 10.0, 100.0):
            for class_weight in ("balanced", None):
                candidates.append(LogisticCandidate(C=C, class_weight=class_weight, normalization=normalization))
    return candidates


def build_model(candidate: LogisticCandidate) -> Pipeline:
    steps = []
    if candidate.normalization == "standard":
        steps.append(("scaler", StandardScaler()))
    elif candidate.normalization == "l2":
        steps.append(("normalizer", Normalizer(norm="l2")))
    elif candidate.normalization != "none":
        raise ValueError(f"unknown normalization: {candidate.normalization}")

    steps.append(
        (
            "classifier",
            LogisticRegression(
                C=candidate.C,
                class_weight=candidate.class_weight,
                penalty=candidate.penalty,
                solver=candidate.solver,
                max_iter=candidate.max_iter,
                random_state=42,
            ),
        )
    )
    return Pipeline(steps)


def score_values(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict(x).astype(np.float64)


def _feature_files(feature_dir: Path, split: str) -> list[Path]:
    folder = feature_dir / split
    files = sorted(p for p in folder.glob("*.npy") if p.name != "labels.npy")
    if not files:
        raise FileNotFoundError(f"no feature files found in {folder}")
    return files


def _load_labels(feature_dir: Path, split: str) -> np.ndarray:
    return np.load(feature_dir / split / "labels.npy")


def _load_feature(feature_dir: Path, split: str, feature_file: str) -> np.ndarray:
    return np.load(feature_dir / split / feature_file)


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


def _rank_key(row: dict[str, Any]) -> tuple[float, float, float, float, float, str]:
    return (
        row["val_tpr_at_fpr"],
        -row["val_fpr"],
        row["val_average_precision"],
        row["val_roc_auc"],
        row["val_f1"],
        row["candidate"],
    )


def validation_search(
    feature_dir: str | Path,
    output_dir: str | Path,
    max_fpr: float = 0.05,
    candidates: list[LogisticCandidate] | None = None,
) -> dict[str, Any]:
    feature_root = Path(feature_dir)
    output_root = Path(output_dir)
    report_dir = output_root / "reports"
    model_dir = output_root / "models"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    candidates = candidates or default_candidates()
    y_train = _load_labels(feature_root, "train")
    y_val = _load_labels(feature_root, "validation")

    rows: list[dict[str, Any]] = []
    trained: dict[tuple[str, str], Any] = {}
    for path in _feature_files(feature_root, "train"):
        feature_file = path.name
        x_train = _load_feature(feature_root, "train", feature_file)
        x_val = _load_feature(feature_root, "validation", feature_file)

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

    rows.sort(key=_rank_key, reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    winner = rows[0]
    winner_model = trained[(winner["feature_file"], winner["candidate"])]
    model_path = model_dir / "winner.joblib"
    joblib.dump(winner_model, model_path)

    metadata_path = feature_root / "metadata.json"
    feature_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    best_config = {
        "selection_policy": "validation_fpr_lte_max_fpr_then_max_tpr",
        "test_used_for_selection": False,
        "max_fpr": max_fpr,
        "model_path": str(model_path),
        "feature_dir": str(feature_root),
        "feature_file": winner["feature_file"],
        "feature_key": winner["feature_key"],
        "threshold": winner["threshold"],
        "candidate": {k: winner[k] for k in ("normalization", "C", "class_weight", "penalty", "solver", "max_iter")},
        "feature_metadata": feature_metadata,
        "validation": winner,
    }

    _write_json(rows, report_dir / "validation_leaderboard.json")
    _write_csv(rows, report_dir / "validation_leaderboard.csv")
    _write_json(best_config, output_root / "best_config.json")
    return best_config


def final_test_evaluation(
    best_config_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg_path = Path(best_config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    feature_root = Path(cfg["feature_dir"])
    out = Path(output_dir) if output_dir else cfg_path.parent
    report_dir = out / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(cfg["model_path"])
    x_test = _load_feature(feature_root, "test", cfg["feature_file"])
    y_test = _load_labels(feature_root, "test")
    scores = score_values(model, x_test)
    metrics = binary_metrics(y_test, scores, float(cfg["threshold"]))

    report = {
        "policy": "final locked-config test evaluation",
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
        f"- F1: `{m['f1']:.4f}`",
        f"- ROC-AUC: `{m['roc_auc']:.4f}`",
        f"- Average Precision: `{m['average_precision']:.4f}`",
        f"- Confusion Matrix: TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
