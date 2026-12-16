#!/bin/bash
# Train missing arms when requested, then perform the paired held-out comparison.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"

RUN_HIERARCHY="${RUN_HIERARCHY:-1}"
RUN_FLAT="${RUN_FLAT:-1}"
SEED_KNOWN_MARKERS="${SEED_KNOWN_MARKERS:-1}"
COMPARE_BOOTSTRAP="${COMPARE_BOOTSTRAP:-10000}"
HIER_LABELS=(Lineage_clean AMR_binary Resistance_Profile_Collapsed)

if [[ "${SEED_KNOWN_MARKERS}" == "1" || "${SEED_KNOWN_MARKERS}" == "true" ]]; then
  HIERARCHY_RUN_NAME="${HIERARCHY_RUN_NAME:-Hierarchy_Lineage_AMR_Resistance_Profile_seeded_01}"
  FLAT_RUN_NAME="${FLAT_RUN_NAME_OVERRIDE:-Flat_Global_Lineage_AMR_Resistance_Profile_seeded_15}"
  COMPARISON_NAME="${COMPARISON_NAME_OVERRIDE:-Hierarchy_vs_Flat_Global_seeded_16}"
else
  HIERARCHY_RUN_NAME="${HIERARCHY_RUN_NAME:-Hierarchy_Lineage_AMR_Resistance_Profile_01}"
  FLAT_RUN_NAME="${FLAT_RUN_NAME_OVERRIDE:-Flat_Global_Lineage_AMR_Resistance_Profile_15}"
  COMPARISON_NAME="${COMPARISON_NAME_OVERRIDE:-Hierarchy_vs_Flat_Global_16}"
fi

if [[ "${RUN_HIERARCHY}" == "1" ]]; then
  echo "Running hierarchical arm (experiment 01)"
  SEED_KNOWN_MARKERS="${SEED_KNOWN_MARKERS}" RUN_NAME_OVERRIDE="${HIERARCHY_RUN_NAME}" GLOBAL_FALLBACK_LABELS=none HIERARCHY_RESUME=0 \
    bash "${SCRIPT_DIR}/01_Lineage_AMR_Resistance_Profile.sh"
fi

if [[ "${RUN_FLAT}" == "1" ]]; then
  echo "Running non-hierarchical flat arm (experiment 15)"
  SEED_KNOWN_MARKERS="${SEED_KNOWN_MARKERS}" FLAT_RUN_NAME_OVERRIDE="${FLAT_RUN_NAME}" FLAT_ALGORITHM=auto RUN_COMPARISON=0 \
    bash "${SCRIPT_DIR}/15_nonhierarchical_global_baseline.sh"
fi

HIERARCHY_EVALUATION_DIR="${HIERARCHY_EVALUATION_DIR:-${BASE_OUT}/${HIERARCHY_RUN_NAME}/evaluate}"
FLAT_EVALUATION_DIR="${FLAT_EVALUATION_DIR:-${BASE_OUT}/${FLAT_RUN_NAME}/evaluate}"
COMPARISON_DIR="${COMPARISON_DIR:-${BASE_OUT}/${COMPARISON_NAME}}"

[[ -f "${HIERARCHY_EVALUATION_DIR}/evaluation_summary.json" ]] || {
  echo "Missing hierarchy evaluation: ${HIERARCHY_EVALUATION_DIR}" >&2
  echo "Re-run with RUN_HIERARCHY=1." >&2
  exit 2
}
[[ -f "${FLAT_EVALUATION_DIR}/evaluation_summary.json" ]] || {
  echo "Missing flat evaluation: ${FLAT_EVALUATION_DIR}" >&2
  echo "Re-run with RUN_FLAT=1." >&2
  exit 2
}

"${PYTHON_BIN}" "${SCRIPT_DIR}/comparison_provenance.py" check "${HIERARCHY_EVALUATION_DIR}" "${FLAT_EVALUATION_DIR}"
cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" -m network_parser.hierarchy_baseline_comparison \
  --hierarchical-evaluation "${HIERARCHY_EVALUATION_DIR}" \
  --flat-evaluation "${FLAT_EVALUATION_DIR}" \
  --hierarchy-labels "${HIER_LABELS[@]}" \
  --n-bootstrap "${COMPARE_BOOTSTRAP}" \
  --random-state "${RANDOM_STATE}" \
  --output-dir "${COMPARISON_DIR}"

echo "Comparison complete: ${COMPARISON_DIR}/comparison_report.md"
