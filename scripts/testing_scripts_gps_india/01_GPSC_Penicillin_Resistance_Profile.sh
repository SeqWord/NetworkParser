#!/bin/bash
# =============================================================================
# GPS India 3-level hierarchy:
#   GPSC → Penicillin → Resistance_Profile
#
# Stages the Nagaraj et al. 2021 train/test FASTQs, calls variants against
# ATCC 700669 when VCFs are not already present, then trains, queries, and
# evaluates. Leakage-aware CV is off unless RUN_LEAKAGE_AWARE_CV=1.
# Skip calling when the VCF directories are already complete:
#   SKIP_VARIANT_CALLING=1 bash 01_GPSC_Penicillin_Resistance_Profile.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"

bash "${SCRIPT_DIR}/00_prepare_inputs.sh"
REQUIRE_VCF=0 bash "${SCRIPT_DIR}/00_preflight.sh"

if [[ "${SKIP_VARIANT_CALLING}" != "1" ]]; then
  bash "${SCRIPT_DIR}/00_call_variants.sh"
fi
REQUIRE_VCF=1 bash "${SCRIPT_DIR}/00_preflight.sh"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

HIER_LABELS=("${HIERARCHY_LABELS[@]}")
RUN_NAME="${RUN_NAME_OVERRIDE:-Hierarchy_GPSC_Penicillin_Resistance_Profile_01}"
RUN_DIR="${BASE_OUT}/${RUN_NAME}"

mkdir -p \
  "${RUN_DIR}" \
  "${RUN_DIR}/query" \
  "${RUN_DIR}/evaluate" \
  "${RUN_DIR}/validate_cv"

cat > "${RUN_DIR}/experiment_manifest.json" <<EOF
{
  "experiment": "01_GPSC_Penicillin_Resistance_Profile",
  "study": "Nagaraj et al. Microbial Genomics 2021;7:000645",
  "hierarchy_labels": ["GPSC", "Penicillin", "Resistance_Profile"],
  "config": "${NETWORKPARSER_CONFIG}",
  "reference_fasta": "${REF_FASTA}",
  "train_genomic": "${TRAIN_GENOMIC}",
  "test_genomic": "${TEST_GENOMIC}",
  "metadata": "${META}",
  "evaluation_metadata": "${EVALUATION_META}",
  "run_dir": "${RUN_DIR}",
  "run_leakage_aware_cv": $( [[ "${RUN_LEAKAGE_AWARE_CV}" == "1" ]] && echo true || echo false ),
  "note": "Penicillin is the meningitis MIC >= 0.12 call. Resistance_Profile collapses PEN-CHL-ERY-COT-TET into Susceptible, Mono, Dual, or MDR. Labels are genome-predicted. ERR2090215 read 1 is the CRAM recovery."
}
EOF

echo "Training ${RUN_NAME}"
"${PYTHON_BIN}" -m network_parser.cli train-hierarchy \
  --config "${NETWORKPARSER_CONFIG}" \
  --genomic "${TRAIN_GENOMIC}" \
  --meta "${META}" \
  --hierarchy_labels "${HIER_LABELS[@]}" \
  --global_fallback_labels "${GLOBAL_FALLBACK_LABELS}" \
  --central_feature_filter_method "${FILTER}" \
  --ref_fasta "${REF_FASTA}" \
  --output_dir "${RUN_DIR}" \
  --n_jobs "${N_JOBS}" \
  $( [[ "${HIERARCHY_RESUME}" == "1" ]] && echo --hierarchy_resume )

echo "Querying held-out VCFs"
"${PYTHON_BIN}" -m network_parser.cli query \
  --config "${NETWORKPARSER_CONFIG}" \
  --genomic "${TEST_GENOMIC}" \
  --bundle "${RUN_DIR}/networkparser_model_bundle.npb" \
  --ref_fasta "${REF_FASTA}" \
  --query_input_type "${QUERY_INPUT_TYPE}" \
  --output_dir "${RUN_DIR}/query" \
  --n_jobs "${N_JOBS}"

echo "Evaluating hierarchy"
"${PYTHON_BIN}" -m network_parser.cli evaluate-hierarchy \
  --predictions "${RUN_DIR}/query/query_predictions.csv" \
  --meta "${EVALUATION_META}" \
  --hierarchy_labels "${HIER_LABELS[@]}" \
  --output_dir "${RUN_DIR}/evaluate"

if [[ "${RUN_LEAKAGE_AWARE_CV}" == "1" ]]; then
  cv_algorithm_args=()
  if [[ -n "${CV_ALGORITHM}" ]]; then
    cv_algorithm_args+=(--algorithm "${CV_ALGORITHM}")
  fi
  for label in "${HIER_LABELS[@]}"; do
    out="${RUN_DIR}/validate_cv/${label}"
    mkdir -p "${out}"
    echo "Running cross-validate for label: ${label}"
    "${PYTHON_BIN}" -m network_parser.cli cross-validate \
      --config "${NETWORKPARSER_CONFIG}" \
      --genomic "${TRAIN_GENOMIC}" \
      --meta "${META}" \
      --label "${label}" \
      --central_feature_filter_method "${FILTER}" \
      --feature_panel_check on \
      --feature_panel_sizes "${CV_PANEL_SIZES}" \
      --n_repeats "${CV_REPEATS}" \
      --n_splits "${CV_SPLITS}" \
      --random_state "${RANDOM_STATE}" \
      --n_jobs "${N_JOBS}" \
      --ref_fasta "${REF_FASTA}" \
      --output_dir "${out}" \
      "${cv_algorithm_args[@]}"
  done
fi

echo "Done: ${RUN_DIR}"
if [[ "${RUN_LEAKAGE_AWARE_CV}" != "1" ]]; then
  echo "Note: leakage-aware CV was skipped. Re-run with RUN_LEAKAGE_AWARE_CV=1 to enable."
fi
