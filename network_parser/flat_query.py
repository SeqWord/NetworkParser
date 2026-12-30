"""Query frozen cohort-wide models for a fixed-lineage holdout comparison."""

from pathlib import Path

import pandas as pd

from network_parser.config import NetworkParserConfig
from network_parser.model_bundle import _load_pickle_or_joblib
from network_parser.model_evaluation import assert_unique_normalized_ids
from network_parser.query_engine import (
    build_query_callability_gates,
    feature_call_metadata_by_sample,
    load_json,
    mask_unverified_query_values,
    predict_labels_and_support,
    write_json,
)
from network_parser.sequence_query_encoder import (
    encode_vcf_query_from_manifest,
    load_feature_manifest,
)
from network_parser.utils import normalize_sample_id


def query_flat_vcfs(
    *,
    genomic_path: str,
    baseline_dir: Path,
    lineage_predictions: Path,
    output_dir: Path,
    config: NetworkParserConfig,
    reuse_vcf_encoding: bool = False,
) -> pd.DataFrame:
    """Predict downstream labels independently of the reused root lineage."""
    separator = "\t" if lineage_predictions.suffix.lower() == ".tsv" else ","
    lineage = pd.read_csv(
        lineage_predictions,
        sep=separator,
        usecols=["sample_id", "predicted_level1"],
        dtype=str,
        keep_default_na=False,
    )
    lineage["sample_id"] = lineage["sample_id"].map(normalize_sample_id)
    assert_unique_normalized_ids(
        lineage["sample_id"], context="shared lineage predictions"
    )
    lineage = lineage.set_index("sample_id")

    panels = {}
    for model_dir in sorted((baseline_dir / "models").glob("level*")):
        summary = load_json(model_dir / "flat_model_summary.json")
        level = int(summary["level_number"])
        if level == 1:
            continue
        if level in panels or summary["status"] != "success":
            raise ValueError(
                f"Invalid frozen model for prediction level {level}: {model_dir}"
            )
        features = pd.read_csv(model_dir / "selected_features.tsv", sep="\t")["feature"]
        if features.empty or features.duplicated().any():
            raise ValueError(
                f"Expected a nonempty ordered panel of unique markers: {model_dir}"
            )
        model_path = model_dir / Path(summary["artifacts"]["model"]).name
        panels[level] = (
            str(summary["label_column"]),
            features.astype(str).tolist(),
            model_path,
        )
    if not panels or sorted(panels) != list(range(2, max(panels) + 1)):
        raise ValueError(
            f"Expected consecutive saved downstream models under {baseline_dir / 'models'}."
        )

    manifest_path = (
        baseline_dir / "input/train_matrix_artifacts/matrices/matrix_feature_manifest.tsv"
    )
    required = list(
        dict.fromkeys(feature for _, features, _ in panels.values() for feature in features)
    )
    missing = set(required).difference(load_feature_manifest(manifest_path)["Feature_ID"])
    if missing:
        raise ValueError(f"The frozen feature manifest lacks {len(missing)} required markers.")

    if reuse_vcf_encoding:
        cache = Path(genomic_path)
        matrix = pd.read_csv(
            cache / "vcf_selected_feature_matrix.csv", usecols=["Sample", *required]
        ).set_index("Sample")
        calls = pd.read_csv(
            cache / "vcf_feature_calls.tsv", sep="\t", low_memory=False
        )
        calls = calls.loc[calls["feature_id"].isin(required)]
    else:
        matrix, _, calls = encode_vcf_query_from_manifest(
            vcf_path=genomic_path,
            feature_manifest_path=str(manifest_path),
            features=required,
            output_dir=str(output_dir / "vcf_query_encoding"),
            config=config,
        )
    matrix.index = matrix.index.map(normalize_sample_id)
    assert_unique_normalized_ids(matrix.index, context="flat query")
    if set(matrix.index) != set(lineage.index):
        raise ValueError(
            "Flat query and shared lineage predictions must contain identical sample IDs."
        )

    call_metadata = {
        normalize_sample_id(sample_id): markers
        for sample_id, markers in feature_call_metadata_by_sample(calls).items()
    }
    if config.fastq_emit_all_sites:
        matrix = mask_unverified_query_values(matrix, call_metadata)
    gates = build_query_callability_gates(
        matrix, required, config=config, feature_metadata_by_sample=call_metadata
    )
    predictions = lineage.reindex(matrix.index).copy()
    gate_table = pd.DataFrame.from_dict(gates, orient="index").reindex(matrix.index)
    predictions["query_feature_recovery_fraction"] = gate_table[
        "feature_recovery_fraction"
    ]
    predictions["query_callable_fraction"] = gate_table["callable_fraction"]
    predictions["query_prediction_action"] = gate_table["prediction_action"]
    for level, (label, features, model_path) in panels.items():
        payload = _load_pickle_or_joblib(model_path)
        level_gates = build_query_callability_gates(
            matrix, features, config=config, feature_metadata_by_sample=call_metadata
        )
        for sample_id, query_gate in gates.items():
            if query_gate["prediction_action"] != "predict":
                level_gates[sample_id] = query_gate.copy()
        labels, support, _ = predict_labels_and_support(
            payload, matrix.loc[:, features], gate_results=level_gates
        )
        predictions[f"level{level}_label_column"] = label
        predictions[f"predicted_level{level}"] = labels
        predictions[f"level{level}_support"] = support
        predictions[f"level{level}_prediction_action"] = [
            level_gates[sample_id]["prediction_action"] for sample_id in matrix.index
        ]

    predictions = predictions.rename_axis("sample_id").reset_index()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "query_predictions.csv", index=False)
    write_json(
        {
            "shared_lineage_predictions": str(lineage_predictions.resolve()),
            "genomic_input": str(Path(genomic_path).resolve()),
            "reused_vcf_encoding": reuse_vcf_encoding,
            "feature_manifest": str(manifest_path.resolve()),
            "models": {label: str(path.resolve()) for label, _, path in panels.values()},
            "callability_gates": gates,
        },
        output_dir / "flat_query_audit.json",
    )
    return predictions
