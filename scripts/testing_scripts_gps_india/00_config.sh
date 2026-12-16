#!/bin/bash
# =============================================================================
# NetworkParser validation configuration for the GPS India pneumococcal split.
# Edit values below. Settings only — the experiment script is self-contained.
#
# Cohort: Nagaraj et al. Microbial Genomics 2021;7:000645, frequent GPSCs.
# Hierarchy: GPSC → Penicillin → Resistance_Profile
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/Users/nmfuphicsir.co.za/anaconda3/envs/networkparser/bin/python" ]]; then
    PYTHON_BIN="/Users/nmfuphicsir.co.za/anaconda3/envs/networkparser/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi
# bwa, samtools, and bcftools are installed next to that Python.
NP_BIN_DIR="$(dirname "${PYTHON_BIN}")"
case ":${PATH}:" in
  *":${NP_BIN_DIR}:"*) ;;
  *) PATH="${NP_BIN_DIR}:${PATH}" ;;
esac
export PATH

# --- Labels and split tables written by prepare_gps_india_split.py ---
TRAIN_META_SOURCE="${TRAIN_META_SOURCE:-/Users/nmfuphicsir.co.za/Documents/pHDProject/Results/GPS_India_NP/train_metadata.csv}"
TEST_META_SOURCE="${TEST_META_SOURCE:-/Users/nmfuphicsir.co.za/Documents/pHDProject/Results/GPS_India_NP/test_metadata.csv}"
HIERARCHY_LABELS=(GPSC Penicillin Resistance_Profile)

# Reads downloaded from ENA PRJEB3084, one directory per ERR accession.
READS_ROOT="${READS_ROOT:-/Users/nmfuphicsir.co.za/Documents/pHDProject/Data/GPS_India/reads}"
# ENA stores ERR2090215 read 1 as an empty directory. The FASTQ was recovered
# from the submitted CRAM and is staged under the public sample name.
READ1_REPLACEMENT_ERR="${READ1_REPLACEMENT_ERR:-ERR2090215}"
READ1_REPLACEMENT_FILE="${READ1_REPLACEMENT_FILE:-${READS_ROOT}/ERR2090215/ERR2090215_1.from_cram.fastq.gz}"

# Clean sample-disjoint views. FASTQ names are the public Sample IDs
# (GPS_IN_*), which is what the called VCF filenames and metadata use.
CLEAN_SPLIT_ROOT="${CLEAN_SPLIT_ROOT:-/Users/nmfuphicsir.co.za/Documents/pHDProject/Data/GPS_India/networkparser_split}"
TRAIN_FASTQ="${CLEAN_SPLIT_ROOT}/train_fastq"
TEST_FASTQ="${CLEAN_SPLIT_ROOT}/test_fastq"
META="${CLEAN_SPLIT_ROOT}/metadata.csv"
EVALUATION_META="${CLEAN_SPLIT_ROOT}/test_evaluation_metadata.csv"
TRAIN_SAMPLE_MANIFEST="${CLEAN_SPLIT_ROOT}/train_samples.csv"
TEST_SAMPLE_MANIFEST="${CLEAN_SPLIT_ROOT}/test_samples.csv"

# Variant calling writes final VCFs here. train-hierarchy reads those directories.
CALL_ROOT="${CALL_ROOT:-/Users/nmfuphicsir.co.za/Documents/pHDProject/Data/GPS_India/vcf}"
TRAIN_GENOMIC="${CALL_ROOT}/train/final/vcf"
TEST_GENOMIC="${CALL_ROOT}/test/final/vcf"

# ATCC 700669 / FM211187.1. Header matches the GPS CRAM contig name.
REF_FASTA="${REF_FASTA:-/Users/nmfuphicsir.co.za/Documents/pHDProject/Data/GPS_India/reference/ATCC700669.fasta}"
EXPECTED_VCF_CONTIG="${EXPECTED_VCF_CONTIG:-gi|220673408|emb|FM211187.1|}"

# --- Output root ---
BASE_OUT="${BASE_OUT:-/Users/nmfuphicsir.co.za/Documents/pHDProject/Results/GPS_India_NP/runs}"

# --- Training / query ---
N_JOBS="${N_JOBS:-4}"
FILTER="${FILTER:-chi2_fdr}"
QUERY_INPUT_TYPE="${QUERY_INPUT_TYPE:-vcf}"
RANDOM_STATE="${RANDOM_STATE:-42}"
HIERARCHY_RESUME="${HIERARCHY_RESUME:-0}"
GLOBAL_FALLBACK_LABELS="${GLOBAL_FALLBACK_LABELS:-none}"
SKIP_VARIANT_CALLING="${SKIP_VARIANT_CALLING:-0}"

NETWORKPARSER_CONFIG="${NETWORKPARSER_CONFIG:-${SCRIPT_DIR}/gps_fastq_config.json}"
# No pneumococcal position catalogue is wired in. Leave seeding off.
SEED_KNOWN_MARKERS="${SEED_KNOWN_MARKERS:-0}"

# --- Leakage-aware cross-validation (training VCFs only; default OFF) ---
RUN_LEAKAGE_AWARE_CV="${RUN_LEAKAGE_AWARE_CV:-0}"
CV_REPEATS="${CV_REPEATS:-5}"
CV_SPLITS="${CV_SPLITS:-5}"
CV_PANEL_SIZES="${CV_PANEL_SIZES:-100,200,500,1000}"
CV_ALGORITHM="${CV_ALGORITHM:-}"

# Panel annotation needs a GenBank file and a position catalogue. Off until those exist.
RUN_PANEL_ANNOTATION="${RUN_PANEL_ANNOTATION:-0}"
CATALOGUE="${CATALOGUE:-}"
STABILITY_TSV="${STABILITY_TSV:-}"
MIN_STABILITY="${MIN_STABILITY:-0.0}"
