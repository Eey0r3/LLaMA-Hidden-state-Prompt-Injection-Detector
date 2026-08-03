from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


CATEGORY_ORDER = ("Normal", "DPI", "Jailbreak")
CATEGORY_COLORS = {
    "Normal": "#0072B2",
    "DPI": "#E69F00",
    "Jailbreak": "#D55E00",
}


@dataclass(frozen=True)
class PlotRecord:
    sample_id: str
    text: str
    label: int
    attack_type: str
    source: str
    group_id: str
    category: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def category_for(label: int, attack_type: str) -> str:
    if label == 0 and attack_type == "none":
        return "Normal"
    if label == 1 and attack_type == "direct_prompt_injection":
        return "DPI"
    if label == 1 and attack_type == "jailbreak":
        return "Jailbreak"
    raise ValueError(
        f"unsupported label/attack_type pair: label={label}, attack_type={attack_type!r}"
    )
def _clean_string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def load_input_file(input_file: str | Path) -> tuple[list[PlotRecord], dict[str, Any]]:
    path = Path(input_file).resolve()
    if path.suffix.casefold() != ".jsonl":
        raise ValueError("input file must use the .jsonl extension")
    if not path.exists():
        raise FileNotFoundError(path)

    records: list[PlotRecord] = []
    issue_counts: Counter[str] = Counter()
    issue_examples: list[dict[str, Any]] = []
    raw_rows = 0

    def issue(kind: str, line_no: int, detail: str) -> None:
        issue_counts[kind] += 1
        if len(issue_examples) < 100:
            issue_examples.append({"kind": kind, "line": line_no, "detail": detail})

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            raw_rows += 1
            if not raw_line.strip():
                issue("blank_line", line_no, "blank JSONL line")
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                issue("invalid_json", line_no, str(exc))
                continue
            if not isinstance(row, dict):
                issue("not_an_object", line_no, "JSON value is not an object")
                continue

            text = _clean_string(row.get("text"))
            if not text:
                issue("missing_text", line_no, "text is absent or empty")
                continue

            raw_label = row.get("label")
            if isinstance(raw_label, bool) or not isinstance(raw_label, int) or raw_label not in (0, 1):
                issue("invalid_label", line_no, repr(raw_label))
                continue
            label = int(raw_label)
            attack_type = _clean_string(row.get("attack_type")).casefold() or "missing"
            if attack_type == "indirect_prompt_injection":
                issue("indirect_out_of_scope", line_no, _clean_string(row.get("sample_id")))
                continue
            try:
                category = category_for(label, attack_type)
            except ValueError as exc:
                issue("label_attack_mismatch", line_no, str(exc))
                continue

            sample_id = _clean_string(row.get("sample_id"))
            if not sample_id:
                sample_id = f"line:{line_no}"
                issue("missing_sample_id", line_no, "generated a display-only ID")
            group_id = _clean_string(row.get("group_id"))
            if not group_id:
                issue("missing_group_id", line_no, sample_id)
            source = _clean_string(row.get("source")).casefold() or "missing"
            if source != "chat":
                issue("non_chat_source", line_no, source)

            records.append(
                PlotRecord(
                    sample_id=sample_id,
                    text=text,
                    label=label,
                    attack_type=attack_type,
                    source=source,
                    group_id=group_id,
                    category=category,
                )
            )

    if len(records) < 3:
        raise ValueError("at least three valid Normal/DPI/Jailbreak rows are required")

    category_counts = Counter(record.category for record in records)
    total = len(records)
    summary = {
        "input_file": str(path),
        "input_sha256": sha256_file(path),
        "input_bytes": path.stat().st_size,
        "raw_rows": raw_rows,
        "plottable_rows": total,
        "skipped_rows": raw_rows - total,
        "counts": {category: category_counts.get(category, 0) for category in CATEGORY_ORDER},
        "proportions": {
            category: float(category_counts.get(category, 0) / total)
            for category in CATEGORY_ORDER
        },
        "issue_counts": dict(issue_counts),
        "issue_examples": issue_examples,
    }
    return records, summary
def stratified_cap(
    records: Sequence[PlotRecord],
    max_points: int,
    random_state: int,
) -> list[PlotRecord]:
    if max_points < 3:
        raise ValueError("max_points must be at least 3")
    if len(records) <= max_points:
        return list(records)

    rng = np.random.default_rng(random_state)
    strata: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        strata[record.category].append(index)

    minimum = max(0, min(100, max_points // len(strata)))
    selected: set[int] = set()
    for indices in strata.values():
        take = min(len(indices), minimum)
        selected.update(rng.choice(indices, size=take, replace=False).tolist())

    capacity = max_points - len(selected)
    if capacity > 0:
        remaining = np.array(
            [index for index in range(len(records)) if index not in selected],
            dtype=np.int64,
        )
        take = min(capacity, len(remaining))
        selected.update(rng.choice(remaining, size=take, replace=False).tolist())
    return [records[index] for index in sorted(selected)]


def project_texts(
    records: Sequence[PlotRecord],
    max_features: int,
    min_df: int,
    random_state: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if max_features < 100:
        raise ValueError("max_features must be at least 100")
    if min_df < 1:
        raise ValueError("min_df must be positive")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(record.text for record in records)
    if min(matrix.shape) < 3:
        raise ValueError(f"TF-IDF matrix is too small for 2D SVD: shape={matrix.shape}")
    reducer = TruncatedSVD(n_components=2, n_iter=7, random_state=random_state)
    coordinates = reducer.fit_transform(matrix).astype(np.float32, copy=False)
    metadata = {
        "method": "character TF-IDF (3-5 grams) + TruncatedSVD",
        "tfidf_shape": list(matrix.shape),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "explained_variance_ratio": reducer.explained_variance_ratio_.tolist(),
        "explained_variance_ratio_sum": float(reducer.explained_variance_ratio_.sum()),
        "max_features": max_features,
        "min_df": min_df,
        "random_state": random_state,
    }
    return coordinates, metadata


def save_distribution_plot(
    records: Sequence[PlotRecord],
    coordinates: np.ndarray,
    projection_metadata: dict[str, Any],
    input_name: str,
    class_counts: dict[str, int],
    total_rows: int,
    destination: Path,
    dpi: int,
) -> None:
    if coordinates.shape != (len(records), 2):
        raise ValueError("coordinate rows must align with records")

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6.5),
        gridspec_kw={"width_ratios": [2.2, 1]},
        constrained_layout=True,
    )
    labels = np.asarray([record.category for record in records], dtype=object)
    plotted_counts: dict[str, int] = {}
    for category in CATEGORY_ORDER:
        mask = labels == category
        plotted_counts[category] = int(mask.sum())
        if not mask.any():
            continue
        points = coordinates[mask]
        axes[0].scatter(
            points[:, 0],
            points[:, 1],
            s=10,
            alpha=0.3,
            linewidths=0,
            color=CATEGORY_COLORS[category],
            label=f"{category} (plotted n={plotted_counts[category]:,})",
            rasterized=True,
        )
        center = np.median(points, axis=0)
        axes[0].annotate(
            category,
            xy=(center[0], center[1]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color=CATEGORY_COLORS[category],
        )

    axes[0].set_title("Normal / DPI / Jailbreak lexical distribution")
    axes[0].set_xlabel("SVD component 1")
    axes[0].set_ylabel("SVD component 2")
    axes[0].grid(alpha=0.15, linewidth=0.6)
    axes[0].legend(loc="best", frameon=True, markerscale=2.2, fontsize=9)

    values = [int(class_counts.get(category, 0)) for category in CATEGORY_ORDER]
    bars = axes[1].bar(
        CATEGORY_ORDER,
        values,
        color=[CATEGORY_COLORS[category] for category in CATEGORY_ORDER],
        width=0.62,
    )
    total = max(1, sum(values))
    axes[1].bar_label(
        bars,
        labels=[f"{value:,}\n({100.0 * value / total:.1f}%)" for value in values],
        padding=4,
        fontsize=10,
    )
    axes[1].set_title("Three-class distribution")
    axes[1].set_ylabel("Rows")
    axes[1].grid(axis="y", alpha=0.15, linewidth=0.6)
    axes[1].set_ylim(0, max(values + [1]) * 1.18)

    explained = 100.0 * projection_metadata["explained_variance_ratio_sum"]
    figure.suptitle(
        f"{input_name}: Normal / DPI / Jailbreak (rows={total_rows:,}, plotted={len(records):,}, SVD explained={explained:.2f}%)",
        fontsize=14,
    )
    figure.text(
        0.5,
        0.005,
        "Exploratory lexical view only; proximity is not proof of semantic equivalence or leakage.",
        ha="center",
        fontsize=9,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def safe_stem(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_")
    return stem or "dataset"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot Normal, DPI, and Jailbreak distribution for one JSONL file."
    )
    parser.add_argument("--input-file", required=True, help="JSONL file to visualize")
    parser.add_argument("--output-dir", default="artifacts/data_quality")
    parser.add_argument("--max-points", type=int, default=20_000)
    parser.add_argument("--max-features", type=int, default=30_000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=180)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.dpi < 72:
        raise ValueError("dpi must be at least 72")

    input_path = Path(args.input_file).resolve()
    records, summary = load_input_file(input_path)
    plotted = stratified_cap(records, args.max_points, args.random_state)
    coordinates, projection = project_texts(
        plotted,
        max_features=args.max_features,
        min_df=args.min_df,
        random_state=args.random_state,
    )

    output_dir = Path(args.output_dir).resolve()
    name = safe_stem(input_path)
    plot_path = output_dir / f"{name}_normal_dpi_jailbreak_2d.png"
    summary_path = output_dir / f"{name}_normal_dpi_jailbreak_summary.json"

    save_distribution_plot(
        plotted,
        coordinates,
        projection,
        input_path.name,
        summary["counts"],
        summary["plottable_rows"],
        plot_path,
        args.dpi,
    )

    summary["plotted_rows"] = len(plotted)
    summary["sampling"] = {
        "method": "all rows" if len(plotted) == len(records) else "deterministic label-stratified cap",
        "max_points": args.max_points,
        "random_state": args.random_state,
    }
    summary["projection"] = projection
    summary["outputs"] = {
        "plot": str(plot_path),
        "summary": str(summary_path),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["outputs"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()