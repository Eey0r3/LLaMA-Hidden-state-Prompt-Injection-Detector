from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from detector.baseline_config import DEFAULT_MAX_LENGTH, DEFAULT_MODEL_ID
from detector.extractor import ExtractorConfig, LlamaHiddenFeatureExtractor, _stream_split_features
from detector.inference import PromptInjectionDetector


class ExtractorEngineeringTests(unittest.TestCase):
    def test_config_is_fail_closed_to_locked_baseline(self):
        with self.assertRaises(TypeError):
            ExtractorConfig()
        config = ExtractorConfig(revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        self.assertEqual(config.model_id, DEFAULT_MODEL_ID)
        self.assertEqual(config.max_length, DEFAULT_MAX_LENGTH)
        with self.assertRaises(ValueError):
            ExtractorConfig(model_id="other/model", revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").validate()
        with self.assertRaises(ValueError):
            ExtractorConfig(trust_remote_code=True, revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").validate()
        with self.assertRaises(ValueError):
            ExtractorConfig(add_generation_prompt=False, revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").validate()

    def test_oom_fallback_does_not_mutate_requested_config(self):
        extractor = object.__new__(LlamaHiddenFeatureExtractor)
        extractor.config = ExtractorConfig(revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", micro_batch=4)
        extractor.effective_micro_batch = 4
        extractor.oom_retries = 0

        def fake_micro(texts, layers, specs, captured):
            if len(texts) > 2:
                raise RuntimeError("CUDA out of memory")
            return {"layer00__last_only": np.ones((len(texts), 2), dtype=np.float32)}

        extractor._extract_micro = fake_micro
        result = extractor._extract_batch(["a", "b", "c", "d"], [0], [], {})
        self.assertEqual(result["layer00__last_only"].shape, (4, 2))
        self.assertEqual(extractor.config.micro_batch, 4)
        self.assertEqual(extractor.effective_micro_batch, 2)

    def test_capture_context_always_removes_hooks(self):
        removed = []

        class Handle:
            def remove(self):
                removed.append(True)

        class Layer:
            def register_forward_hook(self, hook):
                self.hook = hook
                return Handle()

        extractor = object.__new__(LlamaHiddenFeatureExtractor)
        extractor._decoder_layers = lambda: [Layer() for _ in range(32)]
        with extractor.capture_layers([16, 20]):
            pass
        self.assertEqual(removed, [True, True])

    def test_streaming_writes_memmap_batches(self):
        class FakeExtractor:
            def iter_extract(self, texts, layers, feature_modes):
                yield 0, {"layer00__last_only": np.array([[1, 2], [3, 4]], dtype=np.float32)}
                yield 2, {"layer00__last_only": np.array([[5, 6]], dtype=np.float32)}

        with tempfile.TemporaryDirectory() as tmp:
            _stream_split_features(FakeExtractor(), ["a", "b", "c"], Path(tmp), [0], ["last_only"])
            matrix = np.load(Path(tmp) / "layer00__last_only.npy")
            np.testing.assert_array_equal(matrix, np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32))


class InferenceLifecycleTests(unittest.TestCase):
    def test_detector_loads_once_and_hides_text(self):
        config = {
            "feature_key": "layer16__last_only",
            "threshold": 0.5,
            "feature_metadata": {"feature_modes": ["last_only"], "layers": [16]},
        }

        class Classifier:
            def predict_proba(self, matrix):
                return np.array([[0.8, 0.2], [0.1, 0.9]])

        class Extractor:
            calls = 0
            def extract(self, texts, layers, feature_modes):
                self.calls += 1
                return {"layer16__last_only": np.zeros((len(texts), 2), dtype=np.float32)}

        extractor = Extractor()
        with mock.patch(
            "detector.inference.load_detector",
            return_value=(config, Classifier(), extractor),
        ) as loader:
            detector = PromptInjectionDetector("best_config.json")
            rows = detector.predict(["safe", "attack"], request_ids=["r1", "r2"])
            detector.predict(["safe", "attack"])
        loader.assert_called_once()
        self.assertEqual(extractor.calls, 2)
        self.assertNotIn("text", rows[0])
        self.assertEqual(rows[1]["request_id"], "r2")


if __name__ == "__main__":
    unittest.main()
