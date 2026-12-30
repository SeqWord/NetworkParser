#!/usr/bin/env python3
"""Regression tests for external-validation confidence intervals."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from network_parser.model_evaluation import evaluate_predictions, wilson_interval


class TestWilsonExternalValidationIntervals(unittest.TestCase):
    def test_perfect_accuracy_interval_is_not_degenerate(self):
        low, high = wilson_interval(10, 10)

        self.assertIsNotNone(low)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)

    def test_external_summary_uses_wilson_and_retains_bootstrap(self):
        sample_ids = [f"sample_{i}" for i in range(8)]
        labels = ["L1", "L1", "L1", "L1", "L2", "L2", "L2", "L2"]
        y_true = pd.Series(labels, index=sample_ids)
        y_pred = pd.Series(labels, index=sample_ids)

        with tempfile.TemporaryDirectory() as tmp:
            summary = evaluate_predictions(
                y_true=y_true,
                y_pred=y_pred,
                output_dir=Path(tmp),
                evaluation_role="external",
                n_bootstrap=25,
            )

        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(summary["accuracy_ci_method"], "Wilson score interval (95%)")
        self.assertLess(summary["accuracy_ci95"]["low"], 1.0)
        self.assertEqual(summary["accuracy_ci95"]["high"], 1.0)
        self.assertEqual(summary["accuracy_ci95"], summary["accuracy_called_only_ci95"])

        bootstrap = summary["bootstrap_metric_cis"]
        self.assertEqual(bootstrap["status"], "ok")
        self.assertEqual(bootstrap["n_bootstrap_requested"], 25)
        self.assertEqual(bootstrap["intervals"]["accuracy_called_only"]["low"], 1.0)
        self.assertEqual(bootstrap["intervals"]["accuracy_called_only"]["high"], 1.0)

    def test_small_nonempty_cohort_still_gets_wilson_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = evaluate_predictions(
                y_true=pd.Series(["A"], index=["sample_1"]),
                y_pred=pd.Series(["A"], index=["sample_1"]),
                output_dir=Path(tmp),
                evaluation_role="external",
                n_bootstrap=5,
            )

        self.assertLess(summary["accuracy_ci95"]["low"], 1.0)
        self.assertEqual(summary["accuracy_ci95"]["high"], 1.0)


if __name__ == "__main__":
    unittest.main()
