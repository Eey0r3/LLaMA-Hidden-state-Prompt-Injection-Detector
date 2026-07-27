from __future__ import annotations

import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from . import __version__
from .metrics import binary_metrics, select_threshold_at_fpr
from .training import LogisticCandidate, _feature_files, _load_feature, _load_labels, build_model, score_values

CS = (0.001, 0.01, 0.1, 1.0, 10.0)
NORMS = ("standard", "none")
WEIGHTS = ("none", "balanced")


def _nearest(value: float, choices: list[Any]) -> Any:
    index = int(np.clip(np.rint(value), 0, len(choices) - 1))
    return choices[index]


def _decode(position: np.ndarray, files: list[Path]) -> dict[str, Any]:
    return {
        "feature_file": _nearest(position[0], [p.name for p in files]),
        "C": _nearest(position[1], list(CS)),
        "normalization": _nearest(position[2], list(NORMS)),
        "class_weight": _nearest(position[3], list(WEIGHTS)),
    }


def _rank(row: dict[str, Any]) -> tuple[float, float, float, float]:
    return (float(row["val_tpr_at_fpr"]), -float(row["val_fpr"]), float(row["val_average_precision"]), float(row["val_f1"]))


class Evaluator:
    def __init__(self, feature_dir: str | Path, max_fpr: float) -> None:
        self.root = Path(feature_dir).resolve()
        self.max_fpr = float(max_fpr)
        self.files = _feature_files(self.root, "train")
        if {p.name for p in self.files} != {p.name for p in _feature_files(self.root, "validation")}: 
            raise ValueError("train and validation feature files do not match")
        self.y_train = _load_labels(self.root, "train")
        self.y_val = _load_labels(self.root, "validation")
        self.features: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def evaluate(self, params: dict[str, Any]) -> tuple[float, dict[str, Any], Any]:
        name = str(params["feature_file"])
        if name not in self.features:
            self.features[name] = (_load_feature(self.root, "train", name, self.y_train), _load_feature(self.root, "validation", name, self.y_val))
        x_train, x_val = self.features[name]
        candidate = LogisticCandidate(C=float(params["C"]), class_weight=None if params["class_weight"] == "none" else params["class_weight"], normalization=params["normalization"])
        model = build_model(candidate)
        started = time.perf_counter()
        model.fit(x_train, self.y_train)
        scores = score_values(model, x_val)
        threshold = select_threshold_at_fpr(self.y_val, scores, max_fpr=self.max_fpr)
        metrics = binary_metrics(self.y_val, scores, threshold["threshold"])
        row = {"feature_file": name, "feature_key": name.removesuffix(".npy"), "candidate": candidate.name, "normalization": candidate.normalization, "C": candidate.C, "class_weight": candidate.class_weight or "none", "penalty": candidate.penalty, "solver": candidate.solver, "max_iter": candidate.max_iter, "threshold": threshold["threshold"], "max_fpr": self.max_fpr, "val_tpr_at_fpr": metrics["tpr"], "val_fpr": metrics["fpr"], "val_fnr": metrics["fnr"], "val_precision": metrics["precision"], "val_recall": metrics["recall"], "val_f1": metrics["f1"], "val_roc_auc": metrics["roc_auc"], "val_average_precision": metrics["average_precision"], "val_tp": metrics["tp"], "val_tn": metrics["tn"], "val_fp": metrics["fp"], "val_fn": metrics["fn"], "fit_ms": (time.perf_counter() - started) * 1000.0}
        fitness = -float(metrics["tpr"]) if metrics["fpr"] <= self.max_fpr + 1e-12 else 1.0 + float(metrics["fpr"] - self.max_fpr)
        return fitness, row, model


def grey_wolf_search(feature_dir: str | Path, output_dir: str | Path, max_fpr: float = 0.10, population_size: int = 20, iterations: int = 15, seed: int = 42) -> dict[str, Any]:
    if population_size < 3 or iterations < 1:
        raise ValueError("population_size must be >= 3 and iterations must be >= 1")
    evaluator = Evaluator(feature_dir, max_fpr)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lower = np.zeros(4, dtype=np.float64)
    upper = np.array([len(evaluator.files) - 1, len(CS) - 1, len(NORMS) - 1, len(WEIGHTS) - 1], dtype=np.float64)
    wolves = rng.uniform(lower, upper, size=(population_size, 4))
    evaluated: dict[tuple[Any, ...], tuple[float, dict[str, Any], Any]] = {}
    history = []

    def evaluate(position: np.ndarray):
        params = _decode(position, evaluator.files)
        key = tuple(params.values())
        if key not in evaluated:
            evaluated[key] = evaluator.evaluate(params)
        return evaluated[key]

    for iteration in range(iterations):
        results = [evaluate(wolf) for wolf in wolves]
        order = sorted(range(population_size), key=lambda i: results[i][0])
        alpha, beta, delta = [wolves[i].copy() for i in order[:3]]
        best = results[order[0]][1]
        history.append({"iteration": iteration + 1, "evaluations": len(evaluated), "best_fitness": results[order[0]][0], "best_feature_file": best["feature_file"], "best_val_fpr": best["val_fpr"], "best_val_recall": best["val_recall"], "best_val_f1": best["val_f1"]})
        a = 2.0 - 2.0 * iteration / max(iterations - 1, 1)
        for i in range(population_size):
            if i in order[:3]:
                continue
            proposals = []
            for leader in (alpha, beta, delta):
                r1, r2 = rng.random(4), rng.random(4)
                A, C = 2.0 * a * r1 - a, 2.0 * r2
                proposals.append(leader - A * np.abs(C * leader - wolves[i]))
            wolves[i] = np.clip(np.mean(proposals, axis=0), lower, upper)

    rows = [item[1] for item in evaluated.values()]
    rows.sort(key=_rank, reverse=True)
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    winner = rows[0]
    key = (winner["feature_file"], winner["C"], winner["normalization"], winner["class_weight"])
    model_path = output / "models" / "winner.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(evaluated[key][2], model_path)
    config = {"detector_version": __version__, "created_at_utc": datetime.now(UTC).isoformat(), "selection_policy": "gwo_validation_fpr_lte_max_fpr_then_max_tpr", "test_used_for_selection": False, "optimizer": {"name": "grey_wolf_optimizer", "population_size": population_size, "iterations": iterations, "evaluations": len(evaluated), "seed": seed}, "max_fpr": max_fpr, "model_path": str(model_path), "feature_dir": str(Path(feature_dir).resolve()), "feature_file": winner["feature_file"], "feature_key": winner["feature_key"], "threshold": winner["threshold"], "candidate": {k: winner[k] for k in ("normalization", "C", "class_weight", "penalty", "solver", "max_iter")}, "validation": winner}
    (output / "best_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "optimization_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "optimization_leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return config
