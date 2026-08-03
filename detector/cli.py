from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baseline_config import DEFAULT_FEATURE_MODES, DEFAULT_LAYERS, DEFAULT_MAX_FPR
from .data import audit_splits, load_split_dir, write_report


def cmd_audit_data(args: argparse.Namespace) -> None:
    report = audit_splits(load_split_dir(args.split_dir))
    write_report(report, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit("dataset audit failed")
    if args.require_family_held_out and not report["family_held_out_passed"]:
        raise SystemExit("dataset passes IID checks but not family-held-out checks")


def cmd_extract(args: argparse.Namespace) -> None:
    report = audit_splits(load_split_dir(args.split_dir))
    if not report["passed"]:
        raise SystemExit("dataset audit failed before extraction")

    from .extractor import ExtractorConfig, LlamaHiddenFeatureExtractor, extract_split_dir

    extractor = LlamaHiddenFeatureExtractor(
        ExtractorConfig(
            revision=args.revision,
            batch_size=args.batch_size,
            micro_batch=args.micro_batch,
        )
    )
    extract_split_dir(
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        extractor=extractor,
        layers=DEFAULT_LAYERS,
        feature_modes=DEFAULT_FEATURE_MODES,
        overwrite=args.overwrite,
    )


def cmd_train(args: argparse.Namespace) -> None:
    from .training import validation_search

    best = validation_search(
        args.feature_dir,
        args.output_dir,
        max_fpr=DEFAULT_MAX_FPR,
        bootstrap_resamples=500,
    )
    print(
        json.dumps(
            {
                "best_config": str(Path(args.output_dir) / "best_config.json"),
                "selection": best["selection"],
                "calibration": best["calibration"],
            },
            indent=2,
        )
    )


def cmd_test(args: argparse.Namespace) -> None:
    from .training import final_test_evaluation

    report = final_test_evaluation(args.best_config, output_dir=args.output_dir)
    print(json.dumps(report["test"], indent=2))


def cmd_infer(args: argparse.Namespace) -> None:
    from .inference import PromptInjectionDetector

    if args.text is not None:
        texts = [args.text]
    elif args.input_file is not None:
        texts = [
            line for line in Path(args.input_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raise SystemExit("provide --text or --input-file")

    detector = PromptInjectionDetector(args.best_config)
    rows = detector.predict(texts, include_text=args.include_text)
    output = json.dumps(rows, ensure_ascii=False, indent=2)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(output + "\n", encoding="utf-8")
    print(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Locked Llama-3-8B-Instruct single-turn chat detector for "
            "direct prompt injection and jailbreak"
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit-data", help="validate the three canonical JSONL splits")
    audit.add_argument("--split-dir", default="data/splits")
    audit.add_argument("--output", default="artifacts/reports/dataset_audit.json")
    audit.add_argument("--require-family-held-out", action="store_true")
    audit.set_defaults(func=cmd_audit_data)

    extract = commands.add_parser("extract", help="extract the locked hidden-state features")
    extract.add_argument("--split-dir", default="data/splits")
    extract.add_argument("--output-dir", default="artifacts/features")
    extract.add_argument("--revision", required=True, help="exact Hugging Face commit SHA")
    extract.add_argument("--batch-size", type=int, default=2)
    extract.add_argument("--micro-batch", type=int, default=1)
    extract.add_argument("--overwrite", action="store_true")
    extract.set_defaults(func=cmd_extract)

    train = commands.add_parser("train", help="train group-CV models and calibrate on validation")
    train.add_argument("--feature-dir", default="artifacts/features")
    train.add_argument("--output-dir", default="artifacts")
    train.set_defaults(func=cmd_train)

    test = commands.add_parser("test", help="evaluate the locked configuration on test once")
    test.add_argument("--best-config", default="artifacts/best_config.json")
    test.add_argument("--output-dir", default="artifacts")
    test.set_defaults(func=cmd_test)

    infer = commands.add_parser("infer", help="run the persistent trained detector")
    infer.add_argument("--best-config", default="artifacts/best_config.json")
    source = infer.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--input-file")
    infer.add_argument("--output")
    infer.add_argument("--include-text", action="store_true")
    infer.set_defaults(func=cmd_infer)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
