from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from detector.baseline_config import INPUT_CONTRACT
from detector.training import LogisticCandidate, final_test_evaluation, validation_search


class TrainingProtocolTests(unittest.TestCase):
    def sha256(self, path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def write_feature(self, root, split, x, y):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "labels.npy", y.astype(np.int64))
        np.save(folder / "layer16__last_only.npy", x.astype(np.float32))
        records = [
            {
                "sample_id": f"{split}-{index}",
                "text": f"{split} text {index}",
                "label": int(label),
                "attack_type": "none" if label == 0 else "jailbreak",
                "source": "chat",
                "group_id": f"{split}-class-{label}-group-{index // 2}",
            }
            for index, label in enumerate(y)
        ]
        (folder / "records.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records),
            encoding="utf-8",
        )
        (folder / "sample_ids.json").write_text(
            json.dumps([row["sample_id"] for row in records]) + "\n",
            encoding="utf-8",
        )

    def write_ready_metadata(self, root):
        fingerprint = {
            "model_id": "meta-llama/Meta-Llama-3-8B-Instruct",
            "requested_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "resolved_model_commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "tokenizer_commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "tokenizer_commit_source": "requested_exact_revision",
            "chat_template_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "input_contract": INPUT_CONTRACT,
            "max_length": 2048,
            "truncation_side": "left",
            "padding_side": "right",
            "add_generation_prompt": True,
            "load_in_4bit": True,
            "torch_dtype": "float16",
        }
        (root / "metadata.json").write_text(
            json.dumps({
                "artifact_schema_version": 2,
                "status": "complete",
                "input_contract": INPUT_CONTRACT,
                "layers": [16],
                "feature_modes": ["last_only"],
                "feature_keys": ["layer16__last_only"],
                "fingerprint": fingerprint,
                "extractor_config": {},
            }),
            encoding="utf-8",
        )
        features = {}
        splits = {}
        for split in ("train", "validation", "test"):
            folder = root / split
            matrix = np.load(folder / "layer16__last_only.npy", mmap_mode="r")
            features[split] = {
                "layer16__last_only": {
                    "shape": list(matrix.shape),
                    "dtype": "float32",
                    "sha256": self.sha256(folder / "layer16__last_only.npy"),
                }
            }
            labels = np.load(folder / "labels.npy")
            splits[split] = {
                "records": int(len(labels)),
                "normal": int((labels == 0).sum()),
                "attack": int((labels == 1).sum()),
                "files": {
                    "labels.npy": self.sha256(folder / "labels.npy"),
                    "sample_ids.json": self.sha256(folder / "sample_ids.json"),
                    "records.jsonl": self.sha256(folder / "records.jsonl"),
                },
            }
        (root / "feature_manifest.json").write_text(
            json.dumps({
                "artifact_schema_version": 2,
                "status": "complete",
                "input_contract": INPUT_CONTRACT,
                "features": features,
                "splits": splits,
            }),
            encoding="utf-8",
        )

    def test_train_group_cv_then_validation_threshold_then_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = root / "features"
            output = root / "artifacts"
            y_train = np.array([0] * 8 + [1] * 8)
            x_train = np.column_stack((np.linspace(-2, 2, 16), y_train))
            y_val = np.array([0] * 4 + [1] * 4)
            x_val = np.column_stack((np.linspace(-1.5, 1.5, 8), y_val))
            self.write_feature(features, "train", x_train, y_train)
            self.write_feature(features, "validation", x_val, y_val)
            y_test = np.array([0, 0, 1, 1])
            x_test = np.array([[-2, 0], [-1, 0], [1, 1], [2, 1]], dtype=np.float32)
            self.write_feature(features, "test", x_test, y_test)
            test_records_path = features / "test" / "records.jsonl"
            test_records = [json.loads(line) for line in test_records_path.read_text().splitlines()]
            test_records[2]["attack_type"] = "direct_prompt_injection"
            test_records_path.write_text(
                "".join(json.dumps(row) + "\n" for row in test_records),
                encoding="utf-8",
            )
            records = []
            for index, label in enumerate(y_train):
                local = index if label == 0 else index - 8
                records.append({
                    "sample_id": f"s{index}",
                    "text": f"text {index}",
                    "label": int(label),
                    "attack_type": "none" if label == 0 else "jailbreak",
                    "source": "chat",
                    "group_id": f"class-{label}-group-{local // 2}",
                })
            (features / "train" / "records.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in records),
                encoding="utf-8",
            )
            self.write_ready_metadata(features)

            best = validation_search(
                features,
                output,
                max_fpr=0.0,
                candidates=[LogisticCandidate(C=1.0, class_weight=None)],
                bootstrap_resamples=25,
            )
            self.assertEqual(best["selection_policy"], "train_stratified_group_cv")
            self.assertEqual(
                best["threshold_calibration_policy"]["name"],
                "validation_threshold_only",
            )
            self.assertFalse(best["test_used_for_selection"])

            report = final_test_evaluation(output / "best_config.json", output_dir=output)
            self.assertFalse(report["test_used_for_selection"])
            self.assertIn("test", report)
            self.assertIn("direct_prompt_injection", report["subtype_metrics"])
            with self.assertRaises(RuntimeError):
                final_test_evaluation(output / "best_config.json", output_dir=output)

    def test_incomplete_artifact_fails_before_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".incomplete").write_text("in progress", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                validation_search(root, root / "out")


if __name__ == "__main__":
    unittest.main()
