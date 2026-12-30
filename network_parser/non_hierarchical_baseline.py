#!/usr/bin/env python3
"""Independent global-model holdout baseline for hierarchy experiments.

The baseline deliberately removes hierarchical routing: one cohort-wide model is
fit for every requested metadata label.  All other important boundaries are kept
the same as the hierarchy recipes: the same training/test inputs, train-only
feature filtering and panel selection, NetworkParser model selection/training,
and the standard hierarchy holdout evaluation pack.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from network_parser.config import NetworkParserConfig
from network_parser.cross_validation import (
    _drop_invariant_from_training,
    _resolve_fold_algorithm,
)
from network_parser.data_loader import DataLoader
from network_parser.hierarchy_evaluation_pack import run_hierarchy_evaluation_pack
from network_parser.hierarchy_protocol import (
    build_label_training_support_policy,
    load_config,
    run_configured_feature_filter,
    run_feature_panel_check_after_filter,
)
from network_parser.matrix_contract import (
    MissingnessPolicy,
    fit_missingness_state,
    transform_with_missingness_state,
)
from network_parser.ml_protocol import MLProtocolRunner
from network_parser.model_evaluation import (
    assert_unique_normalized_ids,
    score_dicts_to_frame,
)
from network_parser.network_parser import normalize_labels
from network_parser.query_engine import (
    amr_weak_evidence_review_fields,
    low_support_review_fields,
)
from network_parser.utils import normalize_sample_id

logger = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Series, pd.Index)):
        return value.tolist()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _normalise_matrix_ids(matrix: pd.DataFrame, context: str) -> pd.DataFrame:
    out = matrix.copy()
    out.index = out.index.astype(str).map(normalize_sample_id)
    out = out[out.index.astype(str).str.len() > 0]
    assert_unique_normalized_ids(out.index.tolist(), context=context)
    out.columns = out.columns.astype(str)
    return out


def align_test_matrix_to_training_features(
    train_matrix: pd.DataFrame,
    test_matrix: pd.DataFrame,
    *,
    assume_absent_variant_is_reference: bool,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Align test columns without learning anything from held-out labels.

    A feature absent from an entire variant-only held-out VCF cohort is a
    callable reference state only when that policy was explicitly enabled in
    the shared NetworkParser configuration.  Otherwise it remains NaN.
    """
    train_features = train_matrix.columns.astype(str).tolist()
    train_feature_set = set(train_features)
    test_features = set(test_matrix.columns.astype(str))
    missing = [feature for feature in train_features if feature not in test_features]
    extra = [
        feature
        for feature in test_matrix.columns.astype(str)
        if feature not in train_feature_set
    ]

    aligned = test_matrix.reindex(columns=train_features).copy()
    if assume_absent_variant_is_reference and missing:
        aligned.loc[:, missing] = 0.0

    return aligned, {
        "training_feature_count": int(len(train_features)),
        "heldout_feature_count_before_alignment": int(test_matrix.shape[1]),
        "heldout_missing_training_features": int(len(missing)),
        "heldout_extra_features_discarded": int(len(extra)),
        "missing_training_features_filled_as_reference": int(len(missing))
        if assume_absent_variant_is_reference
        else 0,
        "missing_training_features_left_non_callable": int(len(missing))
        if not assume_absent_variant_is_reference
        else 0,
        "assume_absent_variant_is_reference": bool(assume_absent_variant_is_reference),
    }


def _load_inputs(
    *,
    train_genomic: str,
    test_genomic: str,
    train_meta: str,
    output_dir: Path,
    config: NetworkParserConfig,
    ref_fasta: Optional[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    train_loader = DataLoader(config=config, n_jobs=config.n_jobs)
    train_matrix = train_loader.load_genomic_matrix(
        file_path=train_genomic,
        output_dir=str(output_dir / "input" / "train_matrix_artifacts"),
        ref_fasta=ref_fasta,
    )

    # The test loader must retain every observed held-out site.  Supervised and
    # train-cohort structural decisions are still made from train_matrix only.
    test_config = copy.copy(config)
    test_config.min_sample_presence = 1
    test_config.remove_invariant = False
    test_config.min_minor_count = 0
    test_config.matrices_min_count = 0
    test_loader = DataLoader(config=test_config, n_jobs=config.n_jobs)
    test_matrix = test_loader.load_genomic_matrix(
        file_path=test_genomic,
        output_dir=str(output_dir / "input" / "test_matrix_artifacts"),
        ref_fasta=ref_fasta,
    )

    train_matrix = _normalise_matrix_ids(train_matrix, "flat baseline training matrix")
    test_matrix = _normalise_matrix_ids(test_matrix, "flat baseline held-out matrix")
    overlap = sorted(set(train_matrix.index).intersection(test_matrix.index))
    if overlap:
        raise ValueError(
            "Training/test sample leakage in flat baseline: "
            f"{len(overlap)} normalized IDs overlap ({overlap[:20]})."
        )

    aligned_test, alignment = align_test_matrix_to_training_features(
        train_matrix,
        test_matrix,
        assume_absent_variant_is_reference=bool(
            config.assume_absent_variant_is_reference
        ),
    )
    meta = train_loader.load_metadata(
        train_meta,
        output_dir=str(output_dir / "input" / "training_metadata"),
    )
    meta = meta.copy()
    meta.index = meta.index.astype(str).map(normalize_sample_id)
    assert_unique_normalized_ids(meta.index.tolist(), context="flat baseline metadata")

    input_summary = {
        "train_genomic": str(train_genomic),
        "test_genomic": str(test_genomic),
        "train_meta": str(train_meta),
        "training_samples": int(train_matrix.shape[0]),
        "heldout_samples": int(aligned_test.shape[0]),
        "training_features": int(train_matrix.shape[1]),
        "heldout_alignment": alignment,
    }
    _write_json(input_summary, output_dir / "input" / "input_summary.json")
    return train_matrix, aligned_test, meta, input_summary


def _prediction_supports(model: Any, row: pd.Series) -> Dict[str, float]:
    marker_dict: Dict[str, str] = {}
    for feature, value in row.items():
        if pd.isna(value):
            raise ValueError(
                f"Unresolved value reached flat-baseline inference: {feature}"
            )
        numeric = float(value)
        marker_dict[str(feature)] = (
            str(int(numeric)) if numeric.is_integer() else str(numeric)
        )

    result = model.identify(marker_dict)
    raw = result.get("predictions", []) if isinstance(result, dict) else []
    supports: Dict[str, float] = {}
    for item in raw:
        try:
            supports[str(item[0])] = float(item[1])
        except (IndexError, TypeError, ValueError):
            continue
    return supports


def _fit_one_global_model(
    *,
    level_number: int,
    label_column: str,
    train_matrix: pd.DataFrame,
    test_matrix: pd.DataFrame,
    train_meta: pd.DataFrame,
    support_policy: Dict[str, Any],
    config: NetworkParserConfig,
    output_dir: Path,
    algorithm: Optional[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    label_dir = output_dir / f"level{level_number}_{label_column}"
    label_dir.mkdir(parents=True, exist_ok=True)

    if label_column not in train_meta.columns:
        raise ValueError(f"Training metadata missing label column {label_column!r}")
    labels = normalize_labels(
        train_meta[label_column], drop_missing=True, lowercase=False
    )
    labels.index = labels.index.astype(str).map(normalize_sample_id)
    common = train_matrix.index.intersection(labels.index)
    if common.empty:
        raise ValueError(f"No aligned training samples for label {label_column!r}")
    X_train = train_matrix.loc[common].copy()
    y_train = labels.loc[common].astype(str).copy()
    if y_train.nunique(dropna=True) < 2:
        raise ValueError(
            f"Flat model for {label_column!r} requires at least two training classes."
        )

    X_train, X_test, train_variant_features = _drop_invariant_from_training(
        X_train, test_matrix
    )

    policy = MissingnessPolicy.from_config(config)
    X_train_raw, missing_state, missing_fit_audit = fit_missingness_state(
        X_train, policy=policy
    )
    y_train = y_train.loc[X_train_raw.index].copy()
    X_train_imputed, train_transform_audit = transform_with_missingness_state(
        X_train_raw,
        missing_state,
        apply_imputation=True,
        drop_high_missing_samples=False,
    )
    X_test_raw, test_transform_audit = transform_with_missingness_state(
        X_test,
        missing_state,
        apply_imputation=False,
        drop_high_missing_samples=False,
    )
    missing_state.save_json(label_dir / "missingness_state.json")

    stage_name = f"flat_global_{label_column}"
    filter_result = run_configured_feature_filter(
        X=X_train_imputed,
        y=y_train,
        output_base_dir=label_dir / "feature_filtering",
        config=config,
        stage_name=stage_name,
    )

    if bool(config.run_feature_panel_separability_check):
        central_features = [
            str(value)
            for value in filter_result.get(
                "retained_features", filter_result["filtered_matrix"].columns
            )
        ]
        panel_input = dict(filter_result)
        panel_input["filtered_matrix"] = X_train_raw.reindex(
            columns=central_features
        ).copy()
        filter_result = run_feature_panel_check_after_filter(
            filter_result=panel_input,
            y=y_train,
            output_base_dir=label_dir / "feature_panel",
            config=config,
            stage_name=stage_name,
        )

    selected_features = [
        str(value)
        for value in filter_result.get(
            "retained_features", filter_result["filtered_matrix"].columns
        )
        if str(value) in X_train_raw.columns
    ]
    if not selected_features:
        raise ValueError(f"No features selected for flat model {label_column!r}")

    X_train_selected = X_train_raw.reindex(columns=selected_features).copy()
    X_test_selected = X_test_raw.reindex(columns=selected_features).copy()
    panel_summary = filter_result.get("feature_panel_separability")
    if not isinstance(panel_summary, dict):
        panel_summary = {
            "status": "skipped",
            "selection_reason": "feature_panel_check_disabled_by_config",
            "selected_features": int(len(selected_features)),
            "model_training_allowed": True,
        }

    runner = MLProtocolRunner(config=config)
    setattr(runner, "_networkparser_panel_summary", panel_summary)
    setattr(runner, "_networkparser_model_name", stage_name)
    selected_algorithm, selector = _resolve_fold_algorithm(
        runner=runner,
        X_train=X_train_selected,
        y_train=y_train,
        requested_algorithm=algorithm,
    )
    model = runner.train_model(
        genomic_df=X_train_selected,
        labels=y_train,
        algorithm=selected_algorithm,
    )

    threshold_summary: Dict[str, Any]
    try:
        threshold_summary = runner.select_decision_threshold_out_of_fold(
            genomic_df=X_train_selected,
            labels=y_train,
            algorithm=selected_algorithm,
            out_dir=label_dir / "threshold_selection",
            panel_summary=panel_summary,
            model_name=stage_name,
        )
    except Exception as exc:
        logger.warning(
            "Flat baseline threshold selection failed for %s; using configured minimum: %s",
            label_column,
            exc,
        )
        threshold_summary = {"status": "skipped", "reason": str(exc)}
    decision_threshold = float(
        threshold_summary.get(
            "selected_decision_threshold", config.ml_min_decision_threshold
        )
    )

    model_path = label_dir / f"{selected_algorithm}_flat_global_model.pkl"
    runner.save_model(model, model_path)
    pd.DataFrame(
        {
            "rank": np.arange(1, len(selected_features) + 1),
            "feature": selected_features,
        }
    ).to_csv(label_dir / "selected_features.tsv", sep="\t", index=False)

    prepared_test = runner._prepare_protocol_features(
        model, X_test_selected, selected_features
    )
    prediction_rows: List[Dict[str, Any]] = []
    score_mappings: List[Dict[str, float]] = []
    for sample_id, row in prepared_test.iterrows():
        supports = _prediction_supports(model, row)
        score_mappings.append(supports)
        if supports:
            candidate, top_support = max(supports.items(), key=lambda item: item[1])
        else:
            candidate, top_support = "unavailable", 0.0

        if candidate == "unavailable":
            reported = "unavailable"
            prediction_status = "unavailable"
        elif float(top_support) < decision_threshold:
            reported = "not_called"
            prediction_status = "below_decision_threshold"
        else:
            reported = str(candidate)
            prediction_status = "called"

        review_fields: Dict[str, Any] = {}
        if prediction_status == "called":
            reported, review_fields = low_support_review_fields(
                label_column=label_column,
                prediction=reported,
                policy=support_policy,
                config=config,
                prefix=f"level{level_number}",
            )
            if reported != candidate:
                prediction_status = "low_support_review_required"

        raw_values = pd.to_numeric(X_test_selected.loc[sample_id], errors="coerce")
        n_resolved = int(raw_values.notna().sum())
        evidence = {
            "n_resolved_features": n_resolved,
            "resolved_feature_fraction": float(
                n_resolved / max(1, len(selected_features))
            ),
            "resolved_marker_evidence_status": (
                "resolved"
                if n_resolved / max(1, len(selected_features))
                >= float(config.amr_weak_evidence_min_resolved_fraction)
                else "low_resolved_marker_evidence"
            ),
        }
        reported, amr_fields = amr_weak_evidence_review_fields(
            label_column=label_column,
            prediction=reported,
            evidence=evidence,
            config=config,
            prefix=f"level{level_number}",
            escalation_source="flat_global_model",
        )
        review_fields.update(amr_fields)

        prediction_rows.append(
            {
                "sample_id": str(sample_id),
                f"predicted_level{level_number}": str(reported),
                f"level{level_number}_candidate_prediction": str(candidate),
                f"level{level_number}_support_score": float(top_support),
                f"level{level_number}_decision_threshold": decision_threshold,
                f"level{level_number}_prediction_status": prediction_status,
                f"level{level_number}_resolved_feature_fraction": evidence[
                    "resolved_feature_fraction"
                ],
                f"level{level_number}_class_support_json": json.dumps(
                    supports, sort_keys=True
                ),
                **review_fields,
            }
        )

    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(label_dir / "holdout_predictions.tsv", sep="\t", index=False)
    score_df = score_dicts_to_frame(
        sample_ids=predictions["sample_id"].astype(str).tolist(),
        score_dicts=score_mappings,
    )
    score_df.to_csv(label_dir / "holdout_class_support.tsv", sep="\t")

    summary = {
        "status": "success",
        "model_type": "non_hierarchical_global",
        "level_number": int(level_number),
        "label_column": str(label_column),
        "n_training_samples": int(X_train_selected.shape[0]),
        "n_training_classes": int(y_train.nunique(dropna=True)),
        "class_counts": {
            str(key): int(value) for key, value in y_train.value_counts().items()
        },
        "n_heldout_samples_predicted": int(predictions.shape[0]),
        "n_features_after_train_invariant_filter": int(len(train_variant_features)),
        "n_selected_features": int(len(selected_features)),
        "selected_algorithm": str(selected_algorithm),
        "decision_threshold": decision_threshold,
        "selector": selector,
        "threshold_selection": threshold_summary,
        "feature_filtering": filter_result.get("summary", {}),
        "feature_panel": panel_summary,
        "missingness": {
            "fit": missing_fit_audit,
            "train_transform": train_transform_audit,
            "test_transform": test_transform_audit,
        },
        "artifacts": {
            "model": str(model_path),
            "selected_features": str(label_dir / "selected_features.tsv"),
            "holdout_predictions": str(label_dir / "holdout_predictions.tsv"),
            "holdout_class_support": str(label_dir / "holdout_class_support.tsv"),
        },
    }
    _write_json(summary, label_dir / "flat_model_summary.json")
    return predictions, summary


def run_non_hierarchical_holdout_baseline(
    *,
    train_genomic: str,
    test_genomic: str,
    train_meta: str,
    evaluation_meta: str,
    hierarchy_labels: Sequence[str],
    output_dir: str,
    config_path: Optional[str] = None,
    ref_fasta: Optional[str] = None,
    central_feature_filter_method: Optional[str] = None,
    algorithm: Optional[str] = None,
    n_jobs: Optional[int] = None,
    random_state: Optional[int] = None,
    n_bootstrap: int = 500,
    harmonize_resistance_labels: bool = True,
) -> Dict[str, Any]:
    """Train independent global target models and evaluate the held-out cohort."""
    labels = [str(value).strip() for value in hierarchy_labels if str(value).strip()]
    if not labels:
        raise ValueError(
            "At least one hierarchy label is required for the flat baseline."
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    if central_feature_filter_method:
        config.central_feature_filter_method = str(central_feature_filter_method)  # type: ignore[assignment]
    if n_jobs is not None:
        config.n_jobs = int(n_jobs)
    if random_state is not None:
        config.random_state = int(random_state)
        config.rf_selector_random_state = int(random_state)
    config.__post_init__()

    train_matrix, test_matrix, train_metadata, input_summary = _load_inputs(
        train_genomic=train_genomic,
        test_genomic=test_genomic,
        train_meta=train_meta,
        output_dir=out,
        config=config,
        ref_fasta=ref_fasta,
    )
    missing_labels = [label for label in labels if label not in train_metadata.columns]
    if missing_labels:
        raise ValueError(f"Training metadata missing labels: {missing_labels}")

    # Every flat model is trained on its full cohort-wide target.  Retain the
    # same rare-class review threshold, but do not claim a class was excluded
    # by the hierarchy-specific child-node support filter.
    support_policy_config = copy.copy(config)
    support_policy_config.level2_drop_low_support_classes = False
    support_policy = build_label_training_support_policy(
        train_metadata, labels, support_policy_config
    )
    _write_json(support_policy, out / "label_training_support_policy.json")

    combined = pd.DataFrame({"sample_id": test_matrix.index.astype(str)})
    model_summaries: Dict[str, Any] = {}
    for level_number, label in enumerate(labels, start=1):
        level_predictions, model_summary = _fit_one_global_model(
            level_number=level_number,
            label_column=label,
            train_matrix=train_matrix,
            test_matrix=test_matrix,
            train_meta=train_metadata,
            support_policy=support_policy,
            config=config,
            output_dir=out / "models",
            algorithm=algorithm or config.ml_algorithm,
        )
        combined = combined.merge(level_predictions, on="sample_id", how="left")
        model_summaries[label] = model_summary

    query_dir = out / "query"
    query_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = query_dir / "query_predictions.csv"
    combined.to_csv(predictions_path, index=False)

    evaluation = run_hierarchy_evaluation_pack(
        predictions_path=predictions_path,
        meta_path=evaluation_meta,
        hierarchy_labels=labels,
        output_dir=out / "evaluate",
        harmonize_resistance_labels=harmonize_resistance_labels,
        n_bootstrap=int(n_bootstrap),
    )

    summary = {
        "status": "success",
        "experiment": "non_hierarchical_global_baseline",
        "model_definition": (
            "One independent cohort-wide NetworkParser classifier per target; "
            "no parent conditioning and no hierarchical routing."
        ),
        "hierarchy_labels_for_evaluation_only": labels,
        "config_path": str(config_path) if config_path else None,
        "central_feature_filter_method": str(
            config.resolved_central_feature_filter_method
        ),
        "requested_algorithm": str(algorithm or config.ml_algorithm),
        "random_state": int(config.random_state),
        "input": input_summary,
        "models": model_summaries,
        "evaluation": evaluation,
        "artifacts": {
            "predictions": str(predictions_path),
            "evaluation_summary": str(out / "evaluate" / "evaluation_summary.json"),
            "run_summary": str(out / "non_hierarchical_baseline_summary.json"),
        },
    }
    _write_json(summary, out / "non_hierarchical_baseline_summary.json")
    logger.info("Non-hierarchical holdout baseline complete | out=%s", out)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train independent global models for the hierarchy targets and score "
            "them with the standard hierarchy holdout evaluation pack."
        )
    )
    parser.add_argument("--train-genomic", required=True)
    parser.add_argument("--test-genomic", required=True)
    parser.add_argument("--train-meta", required=True)
    parser.add_argument("--evaluation-meta", required=True)
    parser.add_argument("--hierarchy-labels", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--ref-fasta", default=None)
    parser.add_argument("--central-feature-filter-method", default=None)
    parser.add_argument("--algorithm", default="auto")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--no-harmonize-resistance-labels", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    summary = run_non_hierarchical_holdout_baseline(
        train_genomic=args.train_genomic,
        test_genomic=args.test_genomic,
        train_meta=args.train_meta,
        evaluation_meta=args.evaluation_meta,
        hierarchy_labels=args.hierarchy_labels,
        output_dir=args.output_dir,
        config_path=args.config,
        ref_fasta=args.ref_fasta,
        central_feature_filter_method=args.central_feature_filter_method,
        algorithm=args.algorithm,
        n_jobs=args.n_jobs,
        random_state=args.random_state,
        n_bootstrap=args.n_bootstrap,
        harmonize_resistance_labels=not args.no_harmonize_resistance_labels,
    )
    print(json.dumps(summary, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
