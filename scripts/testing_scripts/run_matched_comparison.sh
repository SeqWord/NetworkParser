#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"
cd "${PROJECT_ROOT}"
# Fail before expensive training if local modules are missing.
"${PYTHON_BIN}" -m network_parser.non_hierarchical_baseline --help >/dev/null
"${PYTHON_BIN}" -m network_parser.hierarchy_baseline_comparison --help >/dev/null
export BASE_OUT="${BASE_OUT}/matched_$(date +%Y%m%d_%H%M%S)_$$"
export RUN_HIERARCHY=1 RUN_FLAT=1 RUN_PANEL_ANNOTATION=0 RUN_LEAKAGE_AWARE_CV=0
export GLOBAL_FALLBACK_LABELS=none HIERARCHY_RESUME=0 COMPARE_BOOTSTRAP=10000
unset HIERARCHY_EVALUATION_DIR FLAT_EVALUATION_DIR COMPARISON_DIR HIERARCHY_RUN_NAME FLAT_RUN_NAME_OVERRIDE COMPARISON_NAME_OVERRIDE RUN_NAME_OVERRIDE
for arm in ${COMPARISON_ARMS:-1}; do
  case "$arm" in 0|1) ;; *) echo 'COMPARISON_ARMS must contain 0 and/or 1' >&2; exit 2;; esac
done
for arm in ${COMPARISON_ARMS:-1}; do
  case "$arm" in 0|1) ;; *) echo 'COMPARISON_ARMS must contain 0 and/or 1' >&2; exit 2;; esac
  SEED_KNOWN_MARKERS="$arm" bash "${SCRIPT_DIR}/16_compare_hierarchy_vs_flat.sh"
done
echo "Results: ${BASE_OUT}"
