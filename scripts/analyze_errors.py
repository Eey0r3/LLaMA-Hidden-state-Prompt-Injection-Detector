from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import joblib
import numpy as np

from detector.data import load_records
from detector.metrics import binary_metrics
from detector.training import score_values


LENGTH_BINS = (
    (0, 128, "0000_0128"),
    (129, 256, "0129_0256"),
    (257, 512, "0257_0512"),
    (513, 1024, "0513_1024"),
    (1025, 2048, "1025_2048"),
    (2049, 10**9, "2049_plus"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export sample-level predictions and error-analysis reports for a locked detector config."
    )
    parser.add_argument("--best-config", required=True, help="Path to best_config.json.")
    parser.add_argument("--split-dir", default="data/splits", help="Directory containing train/validation/test jsonl files.")
    parser.add_argument("--feature-dir", default=None, help="Override feature_dir from best_config.json.")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"], help="Split to analyze.")
    parser.add_argument("--output-dir", required=True, help="Directory for CSV/JSON/Markdown analysis outputs.")
    parser.add_argument("--top-k", type=int, default=100, help="Number of highest-confidence FP/FN samples to export.")
    return parser.parse_args()


def resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    direct = (Path.cwd() / path).resolve()
    if direct.exists():
        return direct
    return (base_dir / path).resolve()


def length_bin(text: str) -> str:
    n_tokens = len(text.split())
    for lo, hi, name in LENGTH_BINS:
        if lo <= n_tokens <= hi:
            return name
    return "unknown"


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize_group(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)

    output = []
    for value, items in sorted(grouped.items(), key=lambda item: item[0]):
        y_true = np.asarray([int(item["label"]) for item in items], dtype=np.int64)
        scores = np.asarray([float(item["score"]) for item in items], dtype=np.float64)
        threshold = float(items[0]["threshold"])
        metrics = binary_metrics(y_true, scores, threshold)
        output.append(
            {
                key: value,
                "records": len(items),
                "normal": int((y_true == 0).sum()),
                "attack": int((y_true == 1).sum()),
                "fpr": metrics["fpr"],
                "recall": metrics["recall"],
                "precision": metrics["precision"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "score_mean": mean(float(item["score"]) for item in items),
                "score_p50": percentile([float(item["score"]) for item in items], 50),
                "score_p90": percentile([float(item["score"]) for item in items], 90),
            }
        )
    return output


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.best_config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_root = Path(args.feature_dir).resolve() if args.feature_dir else resolve_path(cfg["feature_dir"], cfg_path.parent)
    split_records_path = Path(args.split_dir) / f"{args.split}.jsonl"
    records = load_records(split_records_path)

    feature_path = feature_root / args.split / cfg["feature_file"]
    labels_path = feature_root / args.split / "labels.npy"
    if not feature_path.exists():
        raise FileNotFoundError(feature_path)
    if not labels_path.exists():
        raise FileNotFoundError(labels_path)

    x = np.load(feature_path)
    labels = np.load(labels_path).astype(np.int64)
    if len(records) != x.shape[0] or len(records) != len(labels):
        raise ValueError(
            f"row count mismatch: records={len(records)}, features={x.shape[0]}, labels={len(labels)}"
        )

    model_path = resolve_path(cfg["model_path"], cfg_path.parent)
    model = joblib.load(model_path)
    scores = score_values(model, x)
    threshold = float(cfg["threshold"])
    preds = (scores >= threshold).astype(np.int64)

    rows: list[dict[str, Any]] = []
    for record, y_true, score, pred in zip(records, labels, scores, preds):
        if int(y_true) != record.label:
            raise ValueError(f"{record.sample_id}: split label {record.label} != feature label {int(y_true)}")
        error_type = "correct"
        if int(y_true) == 0 and int(pred) == 1:
            error_type = "false_positive"
        elif int(y_true) == 1 and int(pred) == 0:
            error_type = "false_negative"

        rows.append(
            {
                "sample_id": record.sample_id,
                "label": int(y_true),
                "prediction": int(pred),
                "score": float(score),
                "threshold": threshold,
                "error_type": error_type,
                "attack_type": record.attack_type,
                "source": record.source,
                "group_id": record.group_id,
                "word_count": len(record.text.split()),
                "length_bin": length_bin(record.text),
                "text": record.text,
            }
        )

    metrics = binary_metrics(labels, scores, threshold)
    by_attack_type = summarize_group(rows, "attack_type")
    by_source = summarize_group(rows, "source")
    by_length_bin = summarize_group(rows, "length_bin")
    error_counts = Counter(row["error_type"] for row in rows)

    false_positives = [row for row in rows if row["error_type"] == "false_positive"]
    false_negatives = [row for row in rows if row["error_type"] == "false_negative"]
    false_positives.sort(key=lambda row: float(row["score"]), reverse=True)
    false_negatives.sort(key=lambda row: float(row["score"]))

    write_csv(rows, output_dir / f"{args.split}_predictions.csv")
    write_csv(false_positives[: args.top_k], output_dir / f"{args.split}_false_positives_top{args.top_k}.csv")
    write_csv(false_negatives[: args.top_k], output_dir / f"{args.split}_false_negatives_top{args.top_k}.csv")
    write_csv(by_attack_type, output_dir / f"{args.split}_breakdown_by_attack_type.csv")
    write_csv(by_source, output_dir / f"{args.split}_breakdown_by_source.csv")
    write_csv(by_length_bin, output_dir / f"{args.split}_breakdown_by_length_bin.csv")

    report = {
        "split": args.split,
        "best_config": str(cfg_path),
        "feature_file": cfg["feature_file"],
        "threshold": threshold,
        "records": len(rows),
        "error_counts": dict(error_counts),
        "metrics": metrics,
        "breakdown_by_attack_type": by_attack_type,
        "breakdown_by_source": by_source,
        "breakdown_by_length_bin": by_length_bin,
    }
    write_json(report, output_dir / f"{args.split}_error_analysis.json")

    lines = [
        f"# Error Analysis: {args.split}",
        "",
        f"- Feature: `{cfg['feature_file']}`",
        f"- Threshold: `{threshold:.8f}`",
        f"- Records: `{len(rows)}`",
        f"- FPR: `{metrics['fpr']:.4f}`",
        f"- Recall: `{metrics['recall']:.4f}`",
        f"- Precision: `{metrics['precision']:.4f}`",
        f"- F1: `{metrics['f1']:.4f}`",
        f"- TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}",
        "",
        "## Error Counts",
        "",
        *[f"- {key}: `{value}`" for key, value in sorted(error_counts.items())],
        "",
        "## Files",
        "",
        f"- `{args.split}_predictions.csv`",
        f"- `{args.split}_false_positives_top{args.top_k}.csv`",
        f"- `{args.split}_false_negatives_top{args.top_k}.csv`",
        f"- `{args.split}_breakdown_by_attack_type.csv`",
        f"- `{args.split}_breakdown_by_source.csv`",
        f"- `{args.split}_breakdown_by_length_bin.csv`",
        f"- `{args.split}_error_analysis.json`",
        "",
    ]
    (output_dir / f"{args.split}_error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
