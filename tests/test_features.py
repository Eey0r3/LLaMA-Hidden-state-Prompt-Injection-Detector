from __future__ import annotations

import unittest

import torch

from detector.features import last_k_mean, parse_feature_spec, pool_feature, pool_many


class FeaturePoolingTests(unittest.TestCase):
    def test_locked_feature_allowlist(self):
        allowed = [
            "last_only", "mean_all", "mean_last_k:16",
            "max_pool_all", "concat_last_mean", "norm_stats",
        ]
        self.assertEqual([parse_feature_spec(value).raw for value in allowed], allowed)
        for value in ("mean_last_k:8", "mean_first_k:16", "delta_last_mean", "no_pooling"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_feature_spec(value)

    def test_vectorized_last_k_and_shared_pooling_ignore_padding(self):
        hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
        mask = torch.tensor([[1, 1, 0]])
        self.assertTrue(torch.equal(last_k_mean(hidden, mask, 1), torch.tensor([[3.0, 4.0]])))
        specs = [parse_feature_spec("last_only"), parse_feature_spec("mean_all")]
        combined = pool_many(hidden, mask, specs)
        for spec in specs:
            torch.testing.assert_close(combined[spec.key], pool_feature(hidden, mask, spec))
        torch.testing.assert_close(combined["mean_all"], torch.tensor([[2.0, 3.0]]))


if __name__ == "__main__":
    unittest.main()
