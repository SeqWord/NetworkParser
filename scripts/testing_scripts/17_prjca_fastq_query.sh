#!/usr/bin/env bash
# Coverage-aware prediction and external evaluation on the 257 PRJCA040523 FASTQ pairs.
#   DRY_RUN=1 bash scripts/testing_scripts/17_prjca_fastq_query.sh
#   LIMIT=1 bash scripts/testing_scripts/17_prjca_fastq_query.sh
#   caffeinate -i bash scripts/testing_scripts/17_prjca_fastq_query.sh
# Select a frozen bundle with MODEL=seeded_01|control_01|seeded_10|control_10.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PHD_ROOT="$(cd "${REPO}/../.." && pwd)"
COHORT="${PHD_ROOT}/Data/PRJCA040523"
FASTQ_ROOT="${FASTQ_ROOT:-${COHORT}/CRA025985}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PHD_ROOT}/Results/PRJCA040523_external}"
NP_ENV="${NP_ENV:-${HOME}/anaconda3/envs/networkparser}"
N_JOBS="${N_JOBS:-6}"
LIMIT="${LIMIT:-257}"
DRY_RUN="${DRY_RUN:-0}"
MODEL="${MODEL:-seeded_01}"

case "${MODEL}" in
  seeded_01) MODEL_RUN=Hierarchy_Lineage_AMR_Resistance_Profile_seeded_01 ;;
  control_01) MODEL_RUN=Hierarchy_Lineage_AMR_Resistance_Profile_01 ;;
  seeded_10|control_10) MODEL_RUN="Phenotype_AMR_Profile_${MODEL}" ;;
  *) echo "Unknown MODEL=${MODEL}. Use seeded_01, control_01, seeded_10 or control_10." >&2; exit 2 ;;
esac
LABELS=(AMR_binary Resistance_Profile_Collapsed)
if [[ "${MODEL}" == *_01 ]]; then
  LABELS=(Lineage_clean "${LABELS[@]}")
fi

BUNDLE="${PHD_ROOT}/Results/All_VCFs/chi2_fdr/${MODEL_RUN}/networkparser_model_bundle.npb"
CONFIG="${REPO}/scripts/testing_scripts_cluster/prjca_coverage_aware_panel_config.json"
REF="${COHORT}/ref/H37Rv_M.tuberculosis_H37Rv.fasta"
RUN_LIST="${COHORT}/scripts/cra025985_eval257_crrs.txt"
META="${COHORT}/meta/networkparser_metadata.csv"
CRR_MAP="${COHORT}/meta/crr_to_strain_map.csv"
PYTHON="${NP_ENV}/bin/python"

for tool in python bwa samtools bcftools; do
  [[ -x "${NP_ENV}/bin/${tool}" ]] || { echo "Missing ${NP_ENV}/bin/${tool}; set NP_ENV to your NetworkParser environment." >&2; exit 2; }
done
for input in "${BUNDLE}" "${CONFIG}" "${REF}" "${REF}.amb" "${REF}.ann" "${REF}.bwt" "${REF}.pac" "${REF}.sa" "${REF}.fai" "${RUN_LIST}" "${META}" "${CRR_MAP}"; do
  [[ -s "${input}" ]] || { echo "Missing input: ${input}" >&2; exit 2; }
done
if ! [[ "${LIMIT}" =~ ^[1-9][0-9]{0,2}$ ]] || (( LIMIT > 257 )); then
  echo "LIMIT must be an integer from 1 to 257." >&2
  exit 2
fi
[[ "${N_JOBS}" =~ ^[1-9][0-9]*$ ]] || { echo "N_JOBS must be a positive integer." >&2; exit 2; }
[[ "${DRY_RUN}" == 0 || "${DRY_RUN}" == 1 ]] || { echo "DRY_RUN must be 0 or 1." >&2; exit 2; }
export PATH="${NP_ENV}/bin:${PATH}"
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

RUN_DIR=""
if [[ "${DRY_RUN}" == 0 ]]; then
  mkdir -p "${OUTPUT_ROOT}"
  RUN_DIR="$(mktemp -d "${OUTPUT_ROOT}/${MODEL_RUN}_chinese_fastq_coverage_aware_n${LIMIT}.XXXXXXXX")"
fi

echo "Bundle: ${BUNDLE}"
echo "FASTQ root: ${FASTQ_ROOT}"
echo "Requested pairs: ${LIMIT}; threads: ${N_JOBS}; labels: ${LABELS[*]}"
echo "Calling: coverage-aware panel_bcftools; unsupported sites are missing."
echo "Output: ${RUN_DIR:-dry run (no files written)}"

# Stage just the official manifest, with one symlink per mate and the paper's
# strain IDs. Check the saved ENA verification markers for each requested pair.
"${PYTHON}" - "${FASTQ_ROOT}" "${RUN_LIST}" "${META}" "${CRR_MAP}" "${LIMIT}" "${RUN_DIR}" "${LABELS[@]}" <<'PY'
import csv
import json
import re
import sys
from pathlib import Path

reads, run_list, meta_path, map_path = map(Path, sys.argv[1:5])
limit, output, *labels = sys.argv[5:]
with run_list.open(newline="") as handle:
    runs = [tuple(value.strip() for value in row) for row in csv.reader(handle, delimiter="\t")
            if row and row[0].strip() and not row[0].lstrip().startswith("#")]
if (len(runs) != 257 or any(len(row) != 2 for row in runs)
        or any(len({row[index] for row in runs}) != 257 for index in (0, 1))):
    raise SystemExit(f"Expected 257 unique CRR/strain pairs in {run_list}.")

with map_path.open(newline="") as handle:
    mapping = {row["CRR"]: row["Strain_ID"] for row in csv.DictReader(handle)}
with meta_path.open(newline="") as handle:
    meta = {row["ID"]: row for row in csv.DictReader(handle)}

staged = []
errors = []
for crr, strain in runs[:int(limit)]:
    if (not re.fullmatch(r"CRR\d+", crr) or not re.fullmatch(r"[MSR]\d+", strain)
            or mapping.get(crr) != strain):
        errors.append(f"{crr}: invalid or inconsistent strain mapping ({strain})")
        continue
    truth = meta.get(strain, {})
    if any(truth.get(label, "").strip().lower() in ("", "na", "nan", "none", "-") for label in labels):
        errors.append(f"{strain}: missing evaluation labels")
    sources = []
    for mate in ("r1", "r2"):
        path = reads / crr / f"{crr}_{mate}.fq.gz"
        try:
            record = json.loads(path.with_name(path.name + ".v2.complete.json").read_text())
            stat = path.stat()
            if (not path.is_file() or stat.st_size <= 0 or record["size"] != stat.st_size
                    or record["mtime_ns"] != stat.st_mtime_ns or record["crr"] != crr
                    or record["mate"] != mate or not re.fullmatch(r"[a-f0-9]{32}", record["md5"])):
                raise ValueError("verification marker does not match the FASTQ")
            sources.append(path.resolve())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{crr}_{mate}: {exc}")
    if len(sources) == 2:
        staged.append((crr, strain, *sources))

if errors:
    raise SystemExit(f"Cohort preflight failed ({len(errors)} issues):\n" + "\n".join(errors[:12]))
print(f"Preflight passed: {len(staged)} verified FASTQ pairs with matching evaluation labels.")
if output:
    out = Path(output)
    links = out / "fastq_links"
    links.mkdir()
    with (out / "staging_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["CRR", "sample_id", "r1", "r2", "staged_r1", "staged_r2"])
        for crr, strain, r1, r2 in staged:
            destinations = [links / f"{strain}_{mate}.fq.gz" for mate in ("r1", "r2")]
            for target, source in zip(destinations, (r1, r2)):
                target.symlink_to(source)
            writer.writerow([crr, strain, r1, r2, *destinations])
PY

if [[ "${DRY_RUN}" == 1 ]]; then
  exit 0
fi

# Record the policy alongside the run. Per-isolate BAMs are temporary to limit
# disk use. The processor retains final panel VCFs, stats and logs.
cp "${CONFIG}" "${RUN_DIR}/query_config.json"
"${PYTHON}" "${COHORT}/scripts/prepare_evaluation_meta.py" \
  --phenotype-meta "${META}" --crr-map "${CRR_MAP}" \
  --staging-manifest "${RUN_DIR}/staging_manifest.csv" \
  --output "${RUN_DIR}/evaluation_metadata.csv"

"${PYTHON}" -m network_parser.cli query \
  --genomic "${RUN_DIR}/fastq_links" --query_input_type fastq \
  --bundle "${BUNDLE}" --ref_fasta "${REF}" --config "${RUN_DIR}/query_config.json" \
  --n_jobs "${N_JOBS}" --fastq_clean_intermediates --fastq_no_auto_index_reference \
  --output_dir "${RUN_DIR}/query" 2>&1 | tee "${RUN_DIR}/query.log"

# The core query can return partial predictions if reads fail to process.
# A valid abstention still has a row, so it counts toward the intended cohort.
PRED="${RUN_DIR}/query/query_predictions.csv"
"${PYTHON}" - "${RUN_DIR}/staging_manifest.csv" "${PRED}" \
  "${RUN_DIR}/query/fastq_query_preprocessing/fastq_processing_summary.json" <<'PY'
from collections import Counter
import csv
import json
import sys

def sample_ids(path):
    with open(path, newline="") as handle:
        return Counter(row["sample_id"] for row in csv.DictReader(handle))

expected, found = map(sample_ids, sys.argv[1:3])
with open(sys.argv[3]) as handle:
    summary = json.load(handle)
total = sum(expected.values())
if (summary["discovered_pairs"] != total or summary["successful_samples"] != total
        or summary["failed_samples"]):
    raise SystemExit(
        f"Evaluation halted: {summary['successful_samples']}/{total} samples preprocessed successfully. "
        "See fastq_processing_summary.json and query.log."
    )
if expected != found:
    missing = ", ".join(sorted((expected - found).keys())[:12]) or "none"
    extra = ", ".join(sorted((found - expected).keys())[:12]) or "none"
    raise SystemExit(f"Evaluation halted: prediction sample set differs (missing: {missing}; unexpected or duplicated: {extra}). See query.log.")
PY

"${PYTHON}" -m network_parser.cli evaluate-hierarchy \
  --predictions "${PRED}" --meta "${RUN_DIR}/evaluation_metadata.csv" \
  --hierarchy_labels "${LABELS[@]}" --harmonize_resistance_labels \
  --output_dir "${RUN_DIR}/evaluate" 2>&1 | tee "${RUN_DIR}/evaluation.log"

printf '\nPredictions: %s\nEvaluation: %s\n' "${PRED}" "${RUN_DIR}/evaluate"
