# GPS India NetworkParser scripts

Same shape as `scripts/testing_scripts` for AFRO-TB. This cohort is the Nagaraj et al. 2021 Indian pneumococcal collection, restricted to GPSCs with at least 5 isolates (337 genomes: 269 train, 68 test).

Hierarchy:

| Level | Column | Meaning |
|-------|--------|---------|
| 1 | `GPSC` | Global Pneumococcal Sequence Cluster |
| 2 | `Penicillin` | Meningitis breakpoint, MIC ≥ 0.12 µg/ml |
| 3 | `Resistance_Profile` | `PEN-CHL-ERY-COT-TET` collapsed to Susceptible, Mono, Dual, or MDR |

Reads live under `Data/GPS_India/reads/<ERR>/`. Preparation renames them, by symlink, to `GPS_IN_*_R1.fastq.gz` and `GPS_IN_*_R2.fastq.gz` so the called VCF name matches the metadata `Sample` column. The `_R1`/`_R2` suffix is required because some public names already end in `_1`. `ERR2090215` read 1 is the CRAM recovery, because ENA published that path as an empty directory.

## Run

```bash
cd scripts/testing_scripts_gps_india
bash 01_GPSC_Penicillin_Resistance_Profile.sh
```

That command stages the split, calls variants against ATCC 700669 (`FM211187.1`) where a VCF is not already present, then trains, queries the held-out VCFs, and evaluates. Calling 337 genomes is the long step. It can be resumed; finished VCFs are skipped.

```bash
SKIP_VARIANT_CALLING=1 bash 01_GPSC_Penicillin_Resistance_Profile.sh
HIERARCHY_RESUME=1 bash 01_GPSC_Penicillin_Resistance_Profile.sh
RUN_LEAKAGE_AWARE_CV=1 bash 01_GPSC_Penicillin_Resistance_Profile.sh
```

There is no pneumococcal position catalogue in this run, so known-marker seeding and panel annotation are off.

## Files

| File | Role |
|------|------|
| `00_config.sh` | Paths, labels, reference, output root |
| `gps_fastq_config.json` | Haploid Illumina calling and the AFRO-style absence-as-reference VCF policy |
| `00_prepare_inputs.sh` | Disjoint FASTQ symlinks plus training and evaluation metadata |
| `00_preflight.sh` | Labels, split isolation, reference contig. `REQUIRE_VCF=1` also checks called VCFs |
| `00_call_variants.sh` | `bwa` / `bcftools` via `FastqProcessor`, resumable |
| `01_GPSC_Penicillin_Resistance_Profile.sh` | Train, query, evaluate |

Outputs go to `Results/GPS_India_NP/runs/Hierarchy_GPSC_Penicillin_Resistance_Profile_01`.
