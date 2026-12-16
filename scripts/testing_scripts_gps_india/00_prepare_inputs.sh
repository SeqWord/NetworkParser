#!/bin/bash
# Stage disjoint train/test FASTQ views named by the public sample ID.
# Source reads are never moved. Only symlinks are created.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"

TRAIN_META_SOURCE="${TRAIN_META_SOURCE}" \
TEST_META_SOURCE="${TEST_META_SOURCE}" \
READS_ROOT="${READS_ROOT}" \
READ1_REPLACEMENT_ERR="${READ1_REPLACEMENT_ERR}" \
READ1_REPLACEMENT_FILE="${READ1_REPLACEMENT_FILE}" \
CLEAN_SPLIT_ROOT="${CLEAN_SPLIT_ROOT}" \
TRAIN_FASTQ="${TRAIN_FASTQ}" \
TEST_FASTQ="${TEST_FASTQ}" \
META="${META}" \
EVALUATION_META="${EVALUATION_META}" \
TRAIN_SAMPLE_MANIFEST="${TRAIN_SAMPLE_MANIFEST}" \
TEST_SAMPLE_MANIFEST="${TEST_SAMPLE_MANIFEST}" \
"${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def fail(message: str) -> None:
    raise SystemExit(f"INPUT PREPARATION ERROR: {message}")


def load_split(path: Path, split: str) -> pd.DataFrame:
    if not path.is_file():
        fail(f"{split} metadata not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "Sample" not in frame.columns or "ERR" not in frame.columns:
        fail(f"{path} must contain Sample and ERR columns")
    frame["Sample"] = frame["Sample"].str.strip()
    frame["ERR"] = frame["ERR"].str.strip()
    if frame["Sample"].duplicated().any() or frame["ERR"].duplicated().any():
        fail(f"duplicate Sample or ERR values in {path}")
    frame["split"] = split
    return frame


def stage_split(frame: pd.DataFrame, destination: Path, reads_root: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    expected: set[str] = set()
    missing: list[str] = []
    created = 0
    replacement_err = os.environ.get("READ1_REPLACEMENT_ERR", "")
    replacement_file = Path(os.environ.get("READ1_REPLACEMENT_FILE", ""))

    for row in frame.itertuples(index=False):
        sample = str(row.Sample)
        err = str(row.ERR)
        run_dir = reads_root / err
        read1 = run_dir / f"{err}_1.fastq.gz"
        read2 = run_dir / f"{err}_2.fastq.gz"
        if not read1.is_file() and err == replacement_err and replacement_file.is_file():
            read1 = replacement_file
        if not read1.is_file() or not read2.is_file():
            missing.append(f"{sample} ({err})")
            continue
        # _R1/_R2, not _1/_2. Sample IDs such as GPS_IN_IIT_1 already end in
        # _1, and the FASTQ parser would treat that as the read number.
        for source, mate in ((read1, "R1"), (read2, "R2")):
            name = f"{sample}_{mate}.fastq.gz"
            expected.add(name)
            target = destination / name
            source = source.resolve()
            if target.is_symlink() and target.resolve() == source:
                continue
            if target.exists() or target.is_symlink():
                if target.is_symlink():
                    target.unlink()
                else:
                    fail(f"refusing to replace a non-symlink: {target}")
            target.symlink_to(source)
            created += 1

    if missing:
        fail(f"{len(missing)} samples are missing a FASTQ pair: {missing[:10]}")

    stale = []
    for path in destination.iterdir():
        if path.name not in expected:
            if path.is_symlink():
                path.unlink()
                stale.append(path.name)
            else:
                fail(f"unexpected non-symlink in {destination}: {path.name}")
    print(
        f"Prepared {destination.name}: samples={len(frame)} "
        f"new_symlinks={created} removed_stale={len(stale)}"
    )


reads_root = Path(os.environ["READS_ROOT"])
if not reads_root.is_dir():
    fail(f"reads directory not found: {reads_root}")

train = load_split(Path(os.environ["TRAIN_META_SOURCE"]), "train")
test = load_split(Path(os.environ["TEST_META_SOURCE"]), "test")
overlap = sorted(set(train["Sample"]) & set(test["Sample"]))
if overlap:
    fail(f"train/test sample overlap: {overlap[:10]}")
err_overlap = sorted(set(train["ERR"]) & set(test["ERR"]))
if err_overlap:
    fail(f"train/test ERR overlap: {err_overlap[:10]}")

clean_root = Path(os.environ["CLEAN_SPLIT_ROOT"])
clean_root.mkdir(parents=True, exist_ok=True)
stage_split(train, Path(os.environ["TRAIN_FASTQ"]), reads_root)
stage_split(test, Path(os.environ["TEST_FASTQ"]), reads_root)

combined = pd.concat([train, test], ignore_index=True)
meta_path = Path(os.environ["META"])
tmp = meta_path.with_name(f".{meta_path.name}.tmp")
combined.to_csv(tmp, index=False)
tmp.replace(meta_path)

evaluation = test.drop(columns=["split"])
evaluation_path = Path(os.environ["EVALUATION_META"])
tmp = evaluation_path.with_name(f".{evaluation_path.name}.tmp")
evaluation.to_csv(tmp, index=False)
tmp.replace(evaluation_path)

for frame, path in (
    (train, Path(os.environ["TRAIN_SAMPLE_MANIFEST"])),
    (test, Path(os.environ["TEST_SAMPLE_MANIFEST"])),
):
    manifest = frame[["Sample", "ERR", "split"]].rename(columns={"Sample": "sample_id"})
    tmp = path.with_name(f".{path.name}.tmp")
    manifest.to_csv(tmp, index=False)
    tmp.replace(path)

print(
    f"Prepared metadata: train={len(train)} test={len(test)} "
    f"path={meta_path}"
)
PY
