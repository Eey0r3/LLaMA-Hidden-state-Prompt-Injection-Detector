from __future__ import annotations

import unittest

import numpy as np

from detector.metrics import binary_metrics, bootstrap_threshold_uncertainty, select_threshold_at_fpr


def reference_threshold(y, scores, max_fpr):
    unique = np.unique(scores.astype(np.float64))
    eps = max(1e-12, float(np.ptp(unique)) * 1e-9)
    thresholds = np.concatenate(([unique.max() + eps], unique[::-1], [unique.min() - eps]))
    feasible = []
    for threshold in thresholds:
        metrics = binary_metrics(y, scores, float(threshold))
        if metrics["fpr"] <= max_fpr:
            feasible.append((metrics["tpr"], -metrics["fpr"], float(threshold), metrics))
    _, _, threshold, metrics = max(feasible)
    return threshold, metrics


class ThresholdTests(unittest.TestCase):
    def test_sorted_threshold_matches_bruteforce_with_ties(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.4, 0.4, 0.4, 0.8, 0.9])
        expected_threshold, expected_metrics = reference_threshold(y, scores, 1 / 3)
        actual = select_threshold_at_fpr(y, scores, max_fpr=1 / 3)
        self.assertEqual(actual["threshold"], expected_threshold)
        self.assertEqual(actual["fpr"], expected_metrics["fpr"])
        self.assertEqual(actual["tpr"], expected_metrics["tpr"])

    def test_bootstrap_is_seeded_and_reports_resolution(self):
        y = np.array([0] * 10 + [1] * 10)
        scores = np.linspace(0, 1, 20)
        first = bootstrap_threshold_uncertainty(y, scores, n_resamples=25, random_state=7)
        second = bootstrap_threshold_uncertainty(y, scores, n_resamples=25, random_state=7)
        self.assertEqual(first, second)
        self.assertEqual(first["fpr_resolution"], 0.1)


if __name__ == "__main__":
    unittest.main()
