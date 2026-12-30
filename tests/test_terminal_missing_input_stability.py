import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from network_parser.config import NetworkParserConfig
from network_parser.matrix_contract import FittedMissingnessState, MissingnessPolicy
from network_parser.query_engine import (
    NetworkParserQueryEngine,
    assess_missing_input_stability,
    build_hierarchical_query_route_audit,
)


class BinaryProfileClassifier:
    def predict(self, values):
        return np.where(values["a"].eq(1) & values["b"].eq(1), "Pre-XDR", "MDR")


def payload(model, features):
    return {
        "model": model,
        "features": features,
        "missingness_state": FittedMissingnessState(
            policy=MissingnessPolicy(impute_strategy="baseline"),
            retained_features=features,
            feature_fill_values={name: 0.0 for name in features},
        ),
    }


class TerminalMissingInputStabilityTests(unittest.TestCase):
    def setUp(self):
        self.labels = ["Lineage", "AMR", "Resistance_Profile"]
        self.X = pd.DataFrame(
            {"known1": [1.0], "known2": [0.0], "a": [np.nan], "b": [np.nan]},
            index=["isol1"],
        )
        self.profile = {
            "status": "success",
            "level_number": 3,
            "label_column": self.labels[2],
            "features": list(self.X.columns),
        }
        self.root = {
            "status": "success",
            "level_number": 1,
            "label_column": self.labels[0],
            "features": ["known1"],
            "children": {
                "L2": {
                    "status": "success",
                    "level_number": 2,
                    "label_column": self.labels[1],
                    "features": ["known2"],
                    "children": {"resistant": self.profile},
                }
            },
        }
        self.engine = NetworkParserQueryEngine.__new__(NetworkParserQueryEngine)
        self.engine.config = NetworkParserConfig()
        self.engine.registry = {}
        self.engine._load_hierarchy_node_payload = Mock(side_effect=self.load_payload)

    @staticmethod
    def load_payload(node):
        level = node["level_number"]
        features = node["features"]
        if level == 3:
            model = BinaryProfileClassifier()
        else:
            model = Mock(spec=["predict"])
            model.predict.side_effect = lambda X: ["L2" if level == 1 else "resistant"] * len(X)
        return features, payload(model, features), None, None

    def query(self):
        return self.engine._traverse_hierarchy_sample(
            sample_id="isol1",
            X_raw=self.X,
            root=self.root,
            label_columns=self.labels,
            raw_available_features=set(self.X.columns),
            sample_feature_metadata={},
            sample_mapping_quality={"callability_gate": {"prediction_action": "predict"}},
            query_input_type="vcf",
            max_markers=0,
            support_policy={},
        )

    def test_withholds_only_terminal_call_when_joint_completion_changes_class(self):
        baseline, _, _ = self.query()
        self.assertEqual(baseline["predicted_level3"], "MDR")
        self.engine.config.query_terminal_stability_max_missing = 8
        row, report, alignment = self.query()
        self.assertEqual(row["predicted_level1"], "L2")
        self.assertEqual(row["predicted_level2"], "resistant")
        self.assertEqual(row["predicted_level3"], "unavailable")
        self.assertEqual(row["hierarchy_terminal_status"], "abstained")
        self.assertEqual(row["hierarchy_terminal_reason"], "terminal_missing_input_review")
        step = report["hierarchy_steps"][-1]
        self.assertTrue(step["callability_gate"]["gate_passed"])
        self.assertEqual(step["missing_input_stability"]["n_completions_scored"], 4)
        self.assertEqual(step["missing_input_stability"]["possible_predictions"], ["MDR", "Pre-XDR"])
        route = build_hierarchical_query_route_audit(
            registry_path="registry.json",
            query_input_type="vcf",
            report_samples=[report],
            alignment_by_node=alignment,
        )
        self.assertEqual(
            route["routes"][0]["steps"][-1]["missing_input_stability"]["status"],
            "unstable",
        )

    def test_stable_terminal_call_is_retained(self):
        self.X.at["isol1", "a"] = 0.0
        self.engine.config.query_terminal_stability_max_missing = 8
        row, report, _ = self.query()
        self.assertEqual(row["predicted_level3"], "MDR")
        checked = report["hierarchy_steps"][-1]["missing_input_stability"]
        self.assertEqual(checked["status"], "stable")
        self.assertEqual(checked["possible_predictions"], ["MDR"])
        self.assertEqual(checked["n_completions_scored"], 2)

    def test_withholds_when_the_search_limit_is_exceeded(self):
        self.engine.config.query_terminal_stability_max_missing = 1
        row, report, _ = self.query()
        self.assertEqual(row["predicted_level3"], "unavailable")
        checked = report["hierarchy_steps"][-1]["missing_input_stability"]
        self.assertEqual(checked["status"], "too_many_missing_features")
        self.assertEqual(checked["n_completions_scored"], 0)

    def test_fallback_must_pass_same_stability_check(self):
        self.engine.config.query_terminal_stability_max_missing = 8
        self.root["children"]["L2"]["children"] = {}
        self.engine._select_terminal_fallback_payload = Mock(
            return_value=(
                {**self.profile, "target_label_column": self.labels[2]},
                "by_parent_label",
            )
        )
        row, report, _ = self.query()
        self.assertEqual(row["predicted_level2"], "resistant")
        self.assertEqual(row["predicted_level3"], "unavailable")
        self.assertEqual(report["hierarchy_steps"][-1]["missing_input_stability"]["status"], "unstable")

    def test_unsupported_feature_encoding_requires_review(self):
        self.X.at["isol1", "known1"] = 2.0
        result = assess_missing_input_stability(
            self.load_payload(self.profile)[1], self.X, "MDR", 8
        )
        self.assertEqual(result["status"], "unsupported_nonbinary_input")
        self.assertEqual(result["n_completions_scored"], 0)


if __name__ == "__main__":
    unittest.main()
