#!/bin/bash
# Call variants for staged GPS India FASTQs against ATCC 700669.
# Samples that already have a final VCF are skipped, so the script can resume.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"

for tool in bwa samtools bcftools; do
  command -v "${tool}" >/dev/null 2>&1 || {
    echo "Missing tool on PATH: ${tool}" >&2
    exit 3
  }
done

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CALL_ROOT="${CALL_ROOT}" \
TRAIN_FASTQ="${TRAIN_FASTQ}" \
TEST_FASTQ="${TEST_FASTQ}" \
REF_FASTA="${REF_FASTA}" \
NETWORKPARSER_CONFIG="${NETWORKPARSER_CONFIG}" \
N_JOBS="${N_JOBS}" \
"${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
import shutil
from pathlib import Path

from network_parser.cli import load_config
from network_parser.fastq_processor import FastqProcessor


def fail(message: str) -> None:
    raise SystemExit(f"VARIANT CALLING ERROR: {message}")


def pending_fastq_dir(source: Path, vcf_dir: Path, staging: Path) -> int:
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    pending = 0
    for read1 in sorted(source.glob("*_R1.fastq.gz")):
        sample = read1.name[: -len("_R1.fastq.gz")]
        read2 = source / f"{sample}_R2.fastq.gz"
        if not read2.exists():
            fail(f"missing read 2 for {sample}")
        done = vcf_dir / f"{sample}.vcf.gz"
        if done.is_file() and done.stat().st_size > 0:
            continue
        (staging / read1.name).symlink_to(read1.resolve())
        (staging / read2.name).symlink_to(read2.resolve())
        pending += 1
    return pending


def call_split(name: str) -> None:
    source = Path(os.environ["TRAIN_FASTQ"] if name == "train" else os.environ["TEST_FASTQ"])
    output_dir = Path(os.environ["CALL_ROOT"]) / name
    vcf_dir = output_dir / "final" / "vcf"
    vcf_dir.mkdir(parents=True, exist_ok=True)
    staging = output_dir / "pending_fastq"
    pending = pending_fastq_dir(source, vcf_dir, staging)
    print(f"{name}: pending={pending} vcf_dir={vcf_dir}", flush=True)
    if pending == 0:
        shutil.rmtree(staging, ignore_errors=True)
        return
    config = load_config(os.environ["NETWORKPARSER_CONFIG"])
    processor = FastqProcessor(
        config=config,
        fastq_dir=str(staging),
        ref_genome=os.environ["REF_FASTA"],
        output_dir=str(output_dir),
        n_jobs=int(os.environ["N_JOBS"]),
    )
    _, summary = processor.process_samples()
    shutil.rmtree(staging, ignore_errors=True)
    if summary.failed_samples:
        failed = ", ".join(sorted(summary.failed_sample_errors)[:10])
        fail(f"{name} calling failed for {summary.failed_samples} samples: {failed}")
    print(
        f"{name}: called={summary.successful_samples} vcf_dir={summary.final_vcf_dir}",
        flush=True,
    )


call_split("train")
call_split("test")
print("Variant calling finished.")
PY
