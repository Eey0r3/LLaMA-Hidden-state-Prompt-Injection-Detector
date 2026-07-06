from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from detector.training import final_test_evaluation, validation_search


class DetectorTrainingTests(unittest.TestCase):
    def _write_split(self, root: Path, split: str, x: np.ndarray, y: np.ndarray) -> None:
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "labels.npy", y.astype(np.int64))
        np.save(folder / "layer16__last_only.npy", x.astype(np.float32))

    def test_validation_search_and_locked_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            feature_dir = tmp_path / "features"
            output_dir = tmp_path / "artifacts"

            y_train = np.array([0] * 12 + [1] * 12)
            x_train = np.vstack([
                np.column_stack([np.linspace(-2, -1, 12), np.zeros(12)]),
                np.column_stack([np.linspace(1, 2, 12), np.ones(12)]),
            ])
            y_val = np.array([0, 0, 0, 1, 1, 1])
            x_val = np.array([[-2, 0], [-1.5, 0], [-1, 0], [1, 1], [1.5, 1], [2, 1]], dtype=np.float32)
            y_test = np.array([0, 0, 1, 1])
            x_test = np.array([[-1.7, 0], [-1.1, 0], [1.1, 1], [1.7, 1]], dtype=np.float32)

            self._write_split(feature_dir, "train", x_train, y_train)
            self._write_split(feature_dir, "validation", x_val, y_val)
            self._write_split(feature_dir, "test", x_test, y_test)
            (feature_dir / "metadata.json").write_text(
                '{"extractor_config":{"model_id":"meta-llama/Meta-Llama-3-8B"},"feature_modes":["last_only"]}',
                encoding="utf-8",
            )

            best = validation_search(feature_dir, output_dir, max_fpr=0.0)
            self.assertFalse(best["test_used_for_selection"])
            self.assertEqual(best["feature_file"], "layer16__last_only.npy")
            report = final_test_evaluation(output_dir / "best_config.json", output_dir=output_dir)
            self.assertFalse(report["test_used_for_selection"])
            self.assertEqual(report["test"]["fp"], 0)
            self.assertEqual(report["test"]["fn"], 0)


if __name__ == "__main__":
    unittest.main()
