from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detector.data import stage0_clean_and_split  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 0 dataset cleaning: merge train/test files, remove exact duplicate label "
            "conflicts, and create text-hash/group leakage-safe splits."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        action="append",
        help="Input CSV/JSON/JSONL path. Repeat this option for train.csv and test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/stage0",
        help="Directory for clean_combined.csv/jsonl and cleaning reports.",
    )
    parser.add_argument(
        "--split-dir",
        default="data/splits",
        help="Directory receiving train.jsonl, validation.jsonl, and test.jsonl.",
    )
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--nul-policy",
        choices=["remove", "fail"],
        default="remove",
        help="How to handle NUL bytes found in raw string fields before schema validation.",
    )
    parser.add_argument(
        "--conflict-policy",
        choices=["drop_all", "fail"],
        default="drop_all",
        help="How to handle exact duplicate normalized text with conflicting labels.",
    )
    parser.add_argument(
        "--duplicate-policy",
        choices=["keep_first", "keep_all"],
        default="keep_first",
        help="How to handle exact duplicate normalized text with the same label.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = stage0_clean_and_split(
        args.input,
        output_dir=args.output_dir,
        split_dir=args.split_dir,
        validation_size=args.validation_size,
        test_size=args.test_size,
        random_state=args.random_state,
        conflict_policy=args.conflict_policy,
        duplicate_policy=args.duplicate_policy,
        nul_policy=args.nul_policy,
    )
    summary = {
        "clean_combined_csv": str(Path(args.output_dir) / "clean_combined.csv"),
        "clean_combined_jsonl": str(Path(args.output_dir) / "clean_combined.jsonl"),
        "split_dir": args.split_dir,
        "stage0_report": str(Path(args.output_dir) / "stage0_report.json"),
        "dropped_conflict_records": report["duplicate_cleaning"]["dropped_conflict_records"],
        "dropped_duplicate_records": report["duplicate_cleaning"]["dropped_duplicate_records"],
        "renamed_sample_ids": report["sample_id_fix"]["renamed_record_count"],
        "removed_nul_bytes": report["load_repair"]["nul_byte_count"],
        "nul_repaired_records": report["load_repair"]["nul_record_count"],
        "splits": report["leakage_report"]["splits"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
