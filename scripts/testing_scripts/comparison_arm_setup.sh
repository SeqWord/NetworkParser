# Sourced by both comparison arms; never reuse a previous output directory.
if [[ -e "${RUN_DIR}" ]]; then
  echo "Refusing to overwrite existing run: ${RUN_DIR}. Choose a new BASE_OUT or run name." >&2
  exit 2
fi
mkdir -p "${RUN_DIR}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/comparison_config.py" "${NETWORKPARSER_CONFIG}" "${RUN_DIR}/effective_config.json" "${SEED_KNOWN_MARKERS}" "${CATALOGUE}" "${RANDOM_STATE}"
export NETWORKPARSER_CONFIG="${RUN_DIR}/effective_config.json"
bash "${SCRIPT_DIR}/00_preflight.sh" "${HIER_LABELS[@]}"
cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/comparison_provenance.py" write "${RUN_DIR}" "${TRAIN_SAMPLE_MANIFEST}" "${TEST_SAMPLE_MANIFEST}" "${META}" "${EVALUATION_META}" "${REF}" "${CATALOGUE}" "${FILTER}" "${RANDOM_STATE}" "${N_JOBS}" "${PROJECT_ROOT}" "${TRAIN_GENOMIC}" "${TEST_GENOMIC}"
