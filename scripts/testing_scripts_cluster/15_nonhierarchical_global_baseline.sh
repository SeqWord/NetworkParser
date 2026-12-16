#!/bin/bash
# CHPC flat global comparator for the seeded experiment-01 hierarchy.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"

bash "${SCRIPT_DIR}/00_prepare_inputs.sh"
bash "${SCRIPT_DIR}/00_preflight.sh" \
  Lineage_clean AMR_binary Resistance_Profile_Collapsed
cd "${PROJECT_ROOT}"

HIER_LABELS=(Lineage_clean AMR_binary Resistance_Profile_Collapsed)
SEED_KNOWN_MARKERS="${SEED_KNOWN_MARKERS:-1}"
FLAT_ALGORITHM="${FLAT_ALGORITHM:-auto}"
EVAL_BOOTSTRAP="${EVAL_BOOTSTRAP:-500}"
COMPARE_BOOTSTRAP="${COMPARE_BOOTSTRAP:-2000}"
RUN_COMPARISON="${RUN_COMPARISON:-1}"

if [[ "${SEED_KNOWN_MARKERS}" == "1" || "${SEED_KNOWN_MARKERS}" == "true" ]]; then
  HIERARCHY_RUN_NAME="${HIERARCHY_RUN_NAME:-Hierarchy_Lineage_AMR_Resistance_Profile_seeded_01}"
  FLAT_RUN_NAME="${FLAT_RUN_NAME_OVERRIDE:-Flat_Global_Lineage_AMR_Resistance_Profile_seeded_15}"
  COMPARISON_NAME="${COMPARISON_NAME_OVERRIDE:-Hierarchy_vs_Flat_Global_seeded_16}"
  SEED_CFG_DIR="${BASE_OUT}/.runtime_configs"
  mkdir -p "${SEED_CFG_DIR}"
  NETWORKPARSER_CONFIG="${SEED_CFG_DIR}/afro_seed_known_markers.runtime.json"
  cat > "${NETWORKPARSER_CONFIG}" <<EOF
{
  "min_gq_per_sample": 0,
  "assume_absent_variant_is_reference": true,
  "seed_known_markers": true,
  "known_markers_path": "${CATALOGUE}",
  "seed_known_markers_mode": "force_include",
  "seed_known_markers_stage_substrings": "amr,resistance,pheno,profile,resistant,susceptible",
  "seed_known_markers_max": null
}
EOF
else
  HIERARCHY_RUN_NAME="${HIERARCHY_RUN_NAME:-Hierarchy_Lineage_AMR_Resistance_Profile_01}"
  FLAT_RUN_NAME="${FLAT_RUN_NAME_OVERRIDE:-Flat_Global_Lineage_AMR_Resistance_Profile_15}"
  COMPARISON_NAME="${COMPARISON_NAME_OVERRIDE:-Hierarchy_vs_Flat_Global_16}"
fi

FLAT_RUN_DIR="${BASE_OUT}/${FLAT_RUN_NAME}"
HIERARCHY_EVALUATION_DIR="${HIERARCHY_EVALUATION_DIR:-${BASE_OUT}/${HIERARCHY_RUN_NAME}/evaluate}"
COMPARISON_DIR="${COMPARISON_DIR:-${BASE_OUT}/${COMPARISON_NAME}}"
mkdir -p "${FLAT_RUN_DIR}"

"${PYTHON_BIN}" -m network_parser.non_hierarchical_baseline \
  --config "${NETWORKPARSER_CONFIG}" \
  --train-genomic "${TRAIN_GENOMIC}" \
  --test-genomic "${TEST_GENOMIC}" \
  --train-meta "${META}" \
  --evaluation-meta "${EVALUATION_META}" \
  --hierarchy-labels "${HIER_LABELS[@]}" \
  --central-feature-filter-method "${FILTER}" \
  --algorithm "${FLAT_ALGORITHM}" \
  --ref-fasta "${REF}" \
  --n-jobs "${N_JOBS}" \
  --random-state "${RANDOM_STATE}" \
  --n-bootstrap "${EVAL_BOOTSTRAP}" \
  --output-dir "${FLAT_RUN_DIR}"

if [[ "${RUN_COMPARISON}" == "1" && -f "${HIERARCHY_EVALUATION_DIR}/evaluation_summary.json" ]]; then
  "${PYTHON_BIN}" -m network_parser.hierarchy_baseline_comparison \
    --hierarchical-evaluation "${HIERARCHY_EVALUATION_DIR}" \
    --flat-evaluation "${FLAT_RUN_DIR}/evaluate" \
    --hierarchy-labels "${HIER_LABELS[@]}" \
    --n-bootstrap "${COMPARE_BOOTSTRAP}" \
    --random-state "${RANDOM_STATE}" \
    --output-dir "${COMPARISON_DIR}"
  echo "Comparison report: ${COMPARISON_DIR}/comparison_report.md"
else
  echo "Flat baseline complete. Hierarchy comparison skipped because its evaluation is absent or RUN_COMPARISON=0."
fi

echo "Done: ${FLAT_RUN_DIR}"

