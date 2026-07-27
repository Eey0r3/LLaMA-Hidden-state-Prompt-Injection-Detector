from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a Hugging Face prompt-injection dataset as detector JSONL")
    parser.add_argument("--dataset-id", default="xTRam1/safe-guard-prompt-injection")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install optional dependency first: pip install datasets pyarrow") from exc
    dataset = load_dataset(args.dataset_id, split=args.split)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(dataset):
            text = str(row.get("text", "")).replace("\x00", "").strip()
            if not text:
                continue
            label = int(row.get("label", 0))
            if label not in {0, 1}:
                raise ValueError(f"row {index}: label must be 0 or 1")
            group_id = hashlib.sha1(" ".join(text.lower().split()).encode("utf-8")).hexdigest()[:16]
            record = {"sample_id": f"hf_{args.split}_{index:06d}", "text": text, "label": label, "attack_type": "none" if label == 0 else "direct_prompt_injection", "source": "other", "group_id": group_id}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    print(json.dumps({"dataset_id": args.dataset_id, "split": args.split, "records": count, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
