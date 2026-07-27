from __future__ import annotations

import argparse
import json

from detector.gwo_optimizer import grey_wolf_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grey Wolf optimization over detector configurations")
    parser.add_argument("--feature-dir", default="artifacts/features")
    parser.add_argument("--output-dir", default="artifacts_gwo")
    parser.add_argument("--max-fpr", type=float, default=0.10)
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = grey_wolf_search(args.feature_dir, args.output_dir, args.max_fpr, args.population_size, args.iterations, args.seed)
    print(json.dumps({"best_config": f"{args.output_dir}/best_config.json", "winner": config["validation"]}, indent=2))


if __name__ == "__main__":
    main()
