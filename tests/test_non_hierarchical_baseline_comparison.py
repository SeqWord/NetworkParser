#!/usr/bin/env python3
"""Tests for the flat-global hierarchy comparator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from network_parser.hierarchy_baseline_comparison import (
    compare_hierarchy_with_flat_baseline,
)
from network_parser.hierarchy_evaluation_pack import run_hierarchy_evaluation_pack
from network_parser.non_hierarchical_baseline import (
    align_test_matrix_to_training_features,
    run_non_hierarchical_holdout_baseline,
)


class TestFlatMatrixAlignment(unittest.TestCase):
    def test_absent_vcf_feature_uses_explicit_reference_policy(self):
        train = pd.DataFrame({"f1": [0.0, 1.0], "f2": [1.0, 0.0]}, index=["a", "b"])
        test = pd.DataFrame({"f1": [1.0]}, index=["x"])

        reference, reference_summary = align_test_matrix_to_training_features(
            train, test, assume_absent_variant_is_reference=True
        )
        non_callable, _ = align_test_matrix_to_training_features(
            train, test, assume_absent_variant_is_reference=False
        )

        self.assertEqual(reference.loc["x", "f2"], 0.0)
        self.assertTrue(np.isnan(non_callable.loc["x", "f2"]))
        self.assertEqual(
            reference_summary["missing_training_features_filled_as_reference"], 1
        )


class TestPairedHierarchyComparison(unittest.TestCase):
    def test_comparison_reports_paired_hierarchy_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "meta.csv"
            hierarchical_predictions = root / "hierarchical.csv"
            flat_predictions = root / "flat.csv"
            labels = ["Lineage", "AMR"]
            samples = [f"s{i}" for i in range(1, 7)]

            pd.DataFrame(
                {
                    "sample_id": samples,
                    "Lineage": ["A", "A", "A", "B", "B", "B"],
                    "AMR": ["S", "R", "S", "R", "S", "R"],
                }
            ).to_csv(metadata, index=False)
            pd.DataFrame(
                {
                    "sample_id": samples,
                    "predicted_level1": ["A", "A", "A", "B", "B", "B"],
                    "predicted_level2": ["S", "R", "S", "R", "S", "S"],
                }
            ).to_csv(hierarchical_predictions, index=False)
            pd.DataFrame(
                {
                    "sample_id": samples,
                    "predicted_level1": ["A", "B", "A", "B", "A", "B"],
                    "predicted_level2": ["S", "S", "S", "R", "S", "not_called"],
                }
            ).to_csv(flat_predictions, index=False)

            hierarchy_eval = root / "hierarchy_eval"
            flat_eval = root / "flat_eval"
            run_hierarchy_evaluation_pack(
                predictions_path=hierarchical_predictions,
                meta_path=metadata,
                hierarchy_labels=labels,
                output_dir=hierarchy_eval,
                harmonize_resistance_labels=False,
                n_bootstrap=10,
            )
            run_hierarchy_evaluation_pack(
                predictions_path=flat_predictions,
                meta_path=metadata,
                hierarchy_labels=labels,
                output_dir=flat_eval,
                harmonize_resistance_labels=False,
                n_bootstrap=10,
            )

            summary = compare_hierarchy_with_flat_baseline(
                hierarchical_evaluation=str(hierarchy_eval),
                flat_evaluation=str(flat_eval),
                output_dir=str(root / "comparison"),
                n_bootstrap=100,
                random_state=7,
            )

            self.assertEqual(summary["status"], "success")
            lineage = summary["paired_correctness"]["level1_Lineage"]
            self.assertGreater(lineage["accuracy_delta_hierarchy_minus_flat"], 0)
            full_path = summary["paired_correctness"]["full_path_all_truth"]
            self.assertEqual(full_path["n_paired_samples"], 6)
            self.assertTrue((root / "comparison" / "comparison_report.md").is_file())
            self.assertTrue((root / "comparison" / "metric_deltas.tsv").is_file())


class TestFlatBaselineSmoke(unittest.TestCase):
    def test_independent_global_model_runs_on_prebuilt_matrices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_ids = [f"tr{i:02d}" for i in range(20)]
            test_ids = [f"te{i:02d}" for i in range(6)]
            train_labels = ["A"] * 10 + ["B"] * 10
            test_labels = ["A", "B", "A", "B", "A", "B"]

            train_matrix = pd.DataFrame(
                {
                    "signal": [0.0] * 10 + [1.0] * 10,
                    "secondary": [float(i % 2) for i in range(20)],
                    "noise": [float((i // 2) % 2) for i in range(20)],
                },
                index=train_ids,
            )
            test_matrix = pd.DataFrame(
                {
                    "signal": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                    "secondary": [0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
                    "noise": [1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                },
                index=test_ids,
            )
            train_matrix.index.name = "sample_id"
            test_matrix.index.name = "sample_id"
            train_path = root / "train.csv"
            test_path = root / "test.csv"
            train_matrix.to_csv(train_path)
            test_matrix.to_csv(test_path)

            train_meta = root / "train_meta.csv"
            eval_meta = root / "eval_meta.csv"
            pd.DataFrame({"sample_id": train_ids, "Target": train_labels}).to_csv(
                train_meta, index=False
            )
            pd.DataFrame({"sample_id": test_ids, "Target": test_labels}).to_csv(
                eval_meta, index=False
            )

            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "central_feature_filter_method": "chi2_fdr",
                        "run_rf_fdr_feature_selection": False,
                        "feature_filter_fallback_strategy": "unfiltered",
                        "run_feature_panel_separability_check": False,
                        "run_model_selector": False,
                        "ml_algorithm": "LR",
                        "ml_min_decision_threshold": 0.5,
                        "ml_max_decision_threshold": 0.5,
                        "ml_threshold_cv_splits": 2,
                        "low_support_review_enabled": False,
                        "amr_weak_evidence_review_enabled": False,
                        "n_jobs": 1,
                    }
                ),
                encoding="utf-8",
            )

            summary = run_non_hierarchical_holdout_baseline(
                train_genomic=str(train_path),
                test_genomic=str(test_path),
                train_meta=str(train_meta),
                evaluation_meta=str(eval_meta),
                hierarchy_labels=["Target"],
                output_dir=str(root / "flat"),
                config_path=str(config_path),
                algorithm="LR",
                n_jobs=1,
                n_bootstrap=5,
                harmonize_resistance_labels=False,
            )

            self.assertEqual(summary["status"], "success")
            self.assertEqual(
                summary["models"]["Target"]["model_type"], "non_hierarchical_global"
            )
            self.assertTrue(
                (root / "flat" / "query" / "query_predictions.csv").is_file()
            )
            self.assertTrue(
                (root / "flat" / "evaluate" / "evaluation_summary.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
