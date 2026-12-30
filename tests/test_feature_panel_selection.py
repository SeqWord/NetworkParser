#!/usr/bin/env python3
"""Regression tests for feature-panel size selection."""

from __future__ import annotations

import unittest

import pandas as pd

from network_parser.config import NetworkParserConfig
from network_parser.feature_panel_selection import _select_panel_row


class TestFeaturePanelSelection(unittest.TestCase):
    def setUp(self):
        self.scores = pd.DataFrame(
            {
                "n_features": [100, 200, 500, 1000],
                "balanced_accuracy": [
                    0.285091,
                    0.763498,
                    0.989536,
                    0.994559,
                ],
            }
        )

    def test_smallest_passing_requires_near_best_performance(self):
        selected, reason = _select_panel_row(
            panel_scores=self.scores,
            metric="balanced_accuracy",
            min_score=0.75,
            selection_rule="smallest_passing",
            best_score_tolerance=0.01,
        )

        self.assertEqual(int(selected["n_features"]), 500)
        self.assertEqual(
            reason, "smallest_passing_panel_within_best_score_tolerance"
        )

    def test_best_passing_still_selects_best_scoring_panel(self):
        selected, reason = _select_panel_row(
            panel_scores=self.scores,
            metric="balanced_accuracy",
            min_score=0.75,
            selection_rule="best_passing",
        )

        self.assertEqual(int(selected["n_features"]), 1000)
        self.assertEqual(reason, "best_panel_meeting_threshold")

    def test_tolerance_is_validated(self):
        with self.assertRaisesRegex(
            ValueError, "feature_panel_best_score_tolerance must be in"
        ):
            NetworkParserConfig(feature_panel_best_score_tolerance=1.1)


if __name__ == "__main__":
    unittest.main()
