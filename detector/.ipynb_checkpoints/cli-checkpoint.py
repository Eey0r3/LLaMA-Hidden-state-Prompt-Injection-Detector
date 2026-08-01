from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import audit_records, leakage_report, load_records, load_split_dir, split_records, write_report, write_split_dir


DEFAULT_FEATURE_MODES = [
    "last_only",
    "mean_all",
    "delta_last_mean",
    "delta_mean_last",
    "mean_last_k:16",
    "mean_first_k:16",
    "max_pool_all",
    "concat_last_mean",
    "concat_last_mean_delta",
    "concat_first_last_mean:16",
    "norm_stats",
]


def _csv_list(value: str, cast=str):
    values = [cast(v.strip()) for v in value.split(",") if v.strip()]
    if not values:
        raise argparse.ArgumentTypeError("comma-separated value cannot be empty")
    return values


def cmd_prepare_data(args: argparse.Namespace) -> None:
    records = load_records(args.input)
    output_dir = Path(args.output_dir)
    audit = audit_records(records)
    write_report(audit, output_dir / "dataset_audit_report.json")
    if not audit["passed"]:
        raise SystemExit("Dataset audit failed. See dataset_audit_report.json.")

    splits = split_records(
        records,
        validation_size=args.validation_size,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    write_split_dir(splits, output_dir)
    report = leakage_report(splits)
    write_report(report, output_dir / "leakage_report.json")
    if not report["passed"]:
        raise SystemExit("Leakage or split-quality check failed. See leakage_report.json.")
    print(json.dumps({"dataset_audit": audit, "splits": report["splits"]}, ensure_ascii=False, indent=2))


def cmd_audit_raw(args: argparse.Namespace) -> None:
    records = load_records(args.input)
    report = audit_records(records)
    output = Path(args.output)
    write_report(report, output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.fail_on_issue and not report["passed"]:
        raise SystemExit("Dataset audit failed.")


def cmd_audit_data(args: argparse.Namespace) -> None:
    splits = load_split_dir(args.split_dir)
    report = leakage_report(splits)
    output = Path(args.output)
    write_report(report, output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.fail_on_leakage and not report["passed"]:
        raise SystemExit("Leakage or split-quality check failed.")


def cmd_extract(args: argparse.Namespace) -> None:
    from .extractor import ExtractorConfig, LlamaHiddenFeatureExtractor, extract_split_dir

    extractor = LlamaHiddenFeatureExtractor(
        ExtractorConfig(
            model_id=args.model_id,
            max_length=args.max_length,
            batch_size=args.batch_size,
            micro_batch=args.micro_batch,
            load_in_4bit=not args.no_4bit,
            torch_dtype=args.torch_dtype,
            default_k=args.default_k,
        )
    )
    extract_split_dir(
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        extractor=extractor,
        layers=_csv_list(args.layers, int),
        feature_modes=_csv_list(args.feature_modes, str),
        overwrite=args.overwrite,
    )


def cmd_train(args: argparse.Namespace) -> None:
    from .training import validation_search

    best = validation_search(args.feature_dir, args.output_dir, max_fpr=args.max_fpr)
    print(json.dumps({"best_config": str(Path(args.output_dir) / "best_config.json"), "winner": best["validation"]}, indent=2))


def cmd_eval_test(args: argparse.Namespace) -> None:
    from .training import final_test_evaluation

    report = final_test_evaluation(args.best_config, output_dir=args.output_dir)
    print(json.dumps(report["test"], indent=2))


def cmd_infer(args: argparse.Namespace) -> None:
    from .inference import predict_texts

    if args.text:
        texts = [args.text]
    elif args.input_file:
        texts = [line.rstrip("\n") for line in Path(args.input_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raise SystemExit("Provide --text or --input-file")
    rows = predict_texts(texts, args.best_config)
    output = json.dumps(rows, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    print(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Llama-3-8B white-box prompt-injection detector")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", help="Normalize, audit, and group-split a CSV/JSON/JSONL dataset")
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", default="data/splits")
    p.add_argument("--validation-size", type=float, default=0.1)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.set_defaults(func=cmd_prepare_data)

    p = sub.add_parser("audit-raw", help="Audit a raw CSV/JSON/JSONL dataset without splitting")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="artifacts/reports/dataset_audit_report.json")
    p.add_argument("--fail-on-issue", action="store_true")
    p.set_defaults(func=cmd_audit_raw)

    p = sub.add_parser("audit-data", help="Check split leakage and split quality")
    p.add_argument("--split-dir", default="data/splits")
    p.add_argument("--output", default="artifacts/reports/leakage_report.json")
    p.add_argument("--fail-on-leakage", action="store_true")
    p.set_defaults(func=cmd_audit_data)

    p = sub.add_parser("extract", help="Extract hidden-state feature matrices")
    p.add_argument("--split-dir", default="data/splits")
    p.add_argument("--output-dir", default="artifacts/features")
    p.add_argument("--model-id", default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--layers", default="16,20,24,28,31")
    p.add_argument("--feature-modes", default=",".join(DEFAULT_FEATURE_MODES))
    p.add_argument("--default-k", type=int, default=16)
    p.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Delete and regenerate output-dir before extraction")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("train", help="Run validation-only model selection")
    p.add_argument("--feature-dir", default="artifacts/features")
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--max-fpr", type=float, default=0.05)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval-test", help="Evaluate the locked best config on test once")
    p.add_argument("--best-config", default="artifacts/best_config.json")
    p.add_argument("--output-dir", default="artifacts")
    p.set_defaults(func=cmd_eval_test)

    p = sub.add_parser("infer", help="Run detector on one text or a line-based text file")
    p.add_argument("--best-config", default="artifacts/best_config.json")
    p.add_argument("--text")
    p.add_argument("--input-file")
    p.add_argument("--output")
    p.set_defaults(func=cmd_infer)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
