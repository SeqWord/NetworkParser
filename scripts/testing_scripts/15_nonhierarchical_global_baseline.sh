#!/bin/bash
# =============================================================================
# Non-hierarchical comparator for experiment 01:
#   independent global models for Lineage_clean, AMR_binary, and
#   Resistance_Profile_Collapsed, evaluated on the identical held-out split.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"


HIER_LABELS=(Lineage_clean AMR_binary Resistance_Profile_Collapsed)
SEED_KNOWN_MARKERS="${SEED_KNOWN_MARKERS:-1}"
FLAT_ALGORITHM="${FLAT_ALGORITHM:-auto}"
EVAL_BOOTSTRAP="${EVAL_BOOTSTRAP:-500}"
COMPARE_BOOTSTRAP="${COMPARE_BOOTSTRAP:-2000}"
RUN_COMPARISON="${RUN_COMPARISON:-0}"

if [[ "${SEED_KNOWN_MARKERS}" == "1" || "${SEED_KNOWN_MARKERS}" == "true" ]]; then
  HIERARCHY_RUN_NAME="${HIERARCHY_RUN_NAME:-Hierarchy_Lineage_AMR_Resistance_Profile_seeded_01}"
  FLAT_RUN_NAME="${FLAT_RUN_NAME_OVERRIDE:-Flat_Global_Lineage_AMR_Resistance_Profile_seeded_15}"
  COMPARISON_NAME="${COMPARISON_NAME_OVERRIDE:-Hierarchy_vs_Flat_Global_seeded_16}"
else
  HIERARCHY_RUN_NAME="${HIERARCHY_RUN_NAME:-Hierarchy_Lineage_AMR_Resistance_Profile_01}"
  FLAT_RUN_NAME="${FLAT_RUN_NAME_OVERRIDE:-Flat_Global_Lineage_AMR_Resistance_Profile_15}"
  COMPARISON_NAME="${COMPARISON_NAME_OVERRIDE:-Hierarchy_vs_Flat_Global_16}"
fi

FLAT_RUN_DIR="${BASE_OUT}/${FLAT_RUN_NAME}"
HIERARCHY_EVALUATION_DIR="${HIERARCHY_EVALUATION_DIR:-${BASE_OUT}/${HIERARCHY_RUN_NAME}/evaluate}"
COMPARISON_DIR="${COMPARISON_DIR:-${BASE_OUT}/${COMPARISON_NAME}}"

RUN_DIR="${FLAT_RUN_DIR}"
if [[ "${FLAT_ALGORITHM}" != auto ]]; then
  echo "Matched baseline requires FLAT_ALGORITHM=auto" >&2
  exit 2
fi
source "${SCRIPT_DIR}/comparison_arm_setup.sh"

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

if [[ "${RUN_COMPARISON}" == "1" ]]; then
  RUN_HIERARCHY=0 RUN_FLAT=0 bash "${SCRIPT_DIR}/16_compare_hierarchy_vs_flat.sh"
fi

echo "Done: ${FLAT_RUN_DIR}"
