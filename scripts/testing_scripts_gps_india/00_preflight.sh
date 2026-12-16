#!/bin/bash
# Validate the GPS India split before a long NetworkParser run.
# Set REQUIRE_VCF=1 after variant calling.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"

fail() {
  echo "PRE-FLIGHT ERROR: $*" >&2
  exit 2
}

[[ -f "${TRAIN_META_SOURCE}" ]] || fail "Train metadata not found: ${TRAIN_META_SOURCE}"
[[ -f "${TEST_META_SOURCE}" ]] || fail "Test metadata not found: ${TEST_META_SOURCE}"
[[ -d "${TRAIN_FASTQ}" ]] || fail "Staged train FASTQs not found: ${TRAIN_FASTQ}"
[[ -d "${TEST_FASTQ}" ]] || fail "Staged test FASTQs not found: ${TEST_FASTQ}"
[[ -f "${META}" ]] || fail "Training metadata not found: ${META}"
[[ -f "${EVALUATION_META}" ]] || fail "Evaluation metadata not found: ${EVALUATION_META}"
[[ -f "${REF_FASTA}" ]] || fail "Reference FASTA not found: ${REF_FASTA}"
[[ -f "${NETWORKPARSER_CONFIG}" ]] || fail "Config not found: ${NETWORKPARSER_CONFIG}"

cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" -m network_parser.cli --help >/dev/null

if [[ "${REQUIRE_VCF:-0}" == "1" ]]; then
  for tool in bwa samtools bcftools; do
    command -v "${tool}" >/dev/null 2>&1 || fail "Missing tool on PATH: ${tool}"
  done
fi

REQUIRE_VCF="${REQUIRE_VCF:-0}" \
TRAIN_FASTQ="${TRAIN_FASTQ}" \
TEST_FASTQ="${TEST_FASTQ}" \
META="${META}" \
EVALUATION_META="${EVALUATION_META}" \
REF_FASTA="${REF_FASTA}" \
EXPECTED_VCF_CONTIG="${EXPECTED_VCF_CONTIG}" \
TRAIN_GENOMIC="${TRAIN_GENOMIC}" \
TEST_GENOMIC="${TEST_GENOMIC}" \
"${PYTHON_BIN}" - "${HIERARCHY_LABELS[@]}" <<'PY'
from __future__ import annotations

import gzip
import os
import sys
from pathlib import Path

import pandas as pd


def fail(message: str) -> None:
    raise SystemExit(f"PRE-FLIGHT ERROR: {message}")


def fastq_ids(root: Path) -> set[str]:
    ids = set()
    for path in root.glob("*_R1.fastq.gz"):
        if not path.is_symlink() and not path.is_file():
            continue
        sample = path.name[: -len("_R1.fastq.gz")]
        mate = root / f"{sample}_R2.fastq.gz"
        if not mate.exists():
            fail(f"missing read 2 for {sample} in {root}")
        ids.add(sample)
    return ids


def vcf_ids(root: Path) -> set[str]:
    if not root.is_dir():
        return set()
    return {
        path.name[: -len(".vcf.gz")]
        for path in root.glob("*.vcf.gz")
        if path.is_file()
    }


def first_contig(path: Path) -> str:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("##contig=<ID="):
                return line.split("##contig=<ID=", 1)[1].split(",", 1)[0].split(">", 1)[0]
            if line and not line.startswith("#"):
                return line.split("\t", 1)[0]
    return ""


labels = sys.argv[1:]
train_ids = fastq_ids(Path(os.environ["TRAIN_FASTQ"]))
test_ids = fastq_ids(Path(os.environ["TEST_FASTQ"]))
if not train_ids or not test_ids:
    fail("staged FASTQ view is empty")
overlap = sorted(train_ids & test_ids)
if overlap:
    fail(f"train/test FASTQ leakage: {overlap[:10]}")

meta = pd.read_csv(os.environ["META"], dtype=str, keep_default_na=False)
evaluation = pd.read_csv(os.environ["EVALUATION_META"], dtype=str, keep_default_na=False)
for frame, name in ((meta, "training metadata"), (evaluation, "evaluation metadata")):
    if "Sample" not in frame.columns:
        fail(f"{name} has no Sample column")
    missing = [label for label in labels if label not in frame.columns]
    if missing:
        fail(f"{name} is missing labels: {missing}")
    if frame["Sample"].duplicated().any():
        fail(f"{name} contains duplicate Sample IDs")

meta_ids = set(meta["Sample"])
if not train_ids <= meta_ids:
    fail(f"train FASTQs missing from metadata: {sorted(train_ids - meta_ids)[:10]}")
evaluation_ids = set(evaluation["Sample"])
if evaluation_ids != test_ids:
    fail(
        "evaluation metadata does not match staged test FASTQs; "
        f"missing={sorted(test_ids - evaluation_ids)[:10]} "
        f"extra={sorted(evaluation_ids - test_ids)[:10]}"
    )

header = Path(os.environ["REF_FASTA"]).read_text(encoding="utf-8", errors="replace").splitlines()[0]
contig = header[1:].split()[0] if header.startswith(">") else ""
expected = os.environ["EXPECTED_VCF_CONTIG"]
if contig != expected:
    fail(f"reference contig is {contig!r}, expected {expected!r}")

if os.environ.get("REQUIRE_VCF") == "1":
    train_vcf = vcf_ids(Path(os.environ["TRAIN_GENOMIC"]))
    test_vcf = vcf_ids(Path(os.environ["TEST_GENOMIC"]))
    if train_vcf != train_ids or test_vcf != test_ids:
        fail(
            "VCF directories do not match the staged split; "
            f"train_missing={sorted(train_ids - train_vcf)[:10]} "
            f"test_missing={sorted(test_ids - test_vcf)[:10]}"
        )
    sample_vcf = next(Path(os.environ["TRAIN_GENOMIC"]).glob("*.vcf.gz"))
    observed = first_contig(sample_vcf)
    if observed != expected:
        fail(f"VCF contig is {observed!r}, expected {expected!r} ({sample_vcf.name})")

print(
    f"Preflight ok: train_fastq={len(train_ids)} test_fastq={len(test_ids)} "
    f"labels={','.join(labels)} require_vcf={os.environ.get('REQUIRE_VCF', '0')}"
)
PY
