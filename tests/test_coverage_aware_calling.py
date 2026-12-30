from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from network_parser.config import NetworkParserConfig
from network_parser.fastq_processor import FastqProcessor
from network_parser.query_engine import mask_unverified_query_values
from network_parser.vcf_call_semantics import (
    CallState,
    VcfQCConfig,
    classify_vcf_record,
)


class TestCoverageAwareCalling(unittest.TestCase):
    def setUp(self) -> None:
        self.qc = VcfQCConfig(
            coverage_aware_all_sites=True,
            min_called_allele_fraction=0.9,
            qual_threshold=30,
            min_dp=10,
            min_gq=20,
            mq_threshold=40,
            mq0f_threshold=0.1,
            biallelic_only=True,
            supported_ploidies=(1,),
            respect_filter=True,
            allowed_filters=("PASS", "."),
            assume_absent_variant_is_reference=False,
            expand_gvcf_ref_blocks=False,
        )

    def _classify(
        self,
        *,
        alt: str,
        qual: str,
        sample: str,
        info: str = "DP=25;MQ=60;MQ0F=0",
    ):
        parts = [
            "chr1",
            "100",
            ".",
            "A",
            alt,
            qual,
            "PASS",
            info,
            "GT:DP:AD:GQ",
            sample,
        ]
        call = classify_vcf_record(parts, qc=self.qc, sample_name="sample")
        self.assertIsNotNone(call)
        return call

    def test_explicit_reference_without_gq_uses_depth_and_allele_fraction(self):
        call = self._classify(alt=".", qual=".", sample="0:25:25:.")
        self.assertEqual(call.state, CallState.CALLED_REFERENCE)
        self.assertEqual(call.called_allele, "A")
        self.assertEqual(call.qc_reasons, [])

    def test_explicit_reference_with_reported_low_gq_is_rejected(self):
        call = self._classify(alt=".", qual=".", sample="0:25:25:5")
        self.assertEqual(call.state, CallState.FILTERED_OR_LOW_QUALITY)
        self.assertIn("coverage_sample_GQ_missing_or_low", call.qc_reasons)

    def test_alternate_call_still_requires_gq(self):
        call = self._classify(alt="G", qual="60", sample="1:25:0,25:.")
        self.assertEqual(call.state, CallState.FILTERED_OR_LOW_QUALITY)
        self.assertIn("coverage_sample_GQ_missing_or_low", call.qc_reasons)

    def test_low_reference_allele_fraction_is_rejected(self):
        call = self._classify(alt=".", qual=".", sample="0:20:17:.")
        self.assertEqual(call.state, CallState.FILTERED_OR_LOW_QUALITY)
        self.assertIn("coverage_called_allele_fraction_low", call.qc_reasons)

    def test_gvcf_reference_block_is_not_accepted_as_all_sites_evidence(self):
        call = self._classify(
            alt="<NON_REF>",
            qual=".",
            sample="0:25:25:.",
            info="END=120;DP=25;MQ=60;MQ0F=0",
        )
        self.assertEqual(call.state, CallState.UNRESOLVED_OR_AMBIGUOUS)
        self.assertIn("coverage_requires_explicit_snp_site", call.qc_reasons)

    def test_query_mask_keeps_only_explicit_callable_states(self):
        matrix = pd.DataFrame(
            {"ref": [0.0], "alt": [1.0], "assumed": [0.0]}, index=["s1"]
        )
        metadata = {
            "s1": {
                "ref": {
                    "call_state": CallState.CALLED_REFERENCE.value,
                    "allele_call": "baseline_match",
                    "assumed_reference": False,
                },
                "alt": {
                    "call_state": CallState.CALLED_ALTERNATE.value,
                    "allele_call": "alt_match",
                    "assumed_reference": False,
                },
                "assumed": {
                    "call_state": CallState.CALLED_REFERENCE.value,
                    "allele_call": "assumed_reference",
                    "assumed_reference": True,
                },
            }
        }
        masked = mask_unverified_query_values(matrix, metadata)
        self.assertEqual(masked.loc["s1", "ref"], 0.0)
        self.assertEqual(masked.loc["s1", "alt"], 1.0)
        self.assertTrue(pd.isna(masked.loc["s1", "assumed"]))

    def test_valid_all_sites_configuration_is_accepted(self):
        config = NetworkParserConfig(
            fastq_emit_all_sites=True,
            fastq_emit_gvcf=False,
            fastq_call_mode="panel_bcftools",
            assume_absent_variant_is_reference=False,
            min_dp_per_sample=10,
            min_gq_per_sample=20,
            fastq_min_mapping_quality=40,
            mq_threshold=40,
        )
        self.assertTrue(config.fastq_emit_all_sites)

    def test_all_sites_configuration_rejects_absence_as_reference(self):
        with self.assertRaisesRegex(ValueError, "strict absence handling"):
            NetworkParserConfig(
                fastq_emit_all_sites=True,
                fastq_emit_gvcf=False,
                fastq_call_mode="panel_bcftools",
                assume_absent_variant_is_reference=True,
                min_dp_per_sample=10,
                min_gq_per_sample=20,
                fastq_min_mapping_quality=40,
                mq_threshold=40,
            )

    def test_fastq_all_sites_command_emits_explicit_calls_and_evidence_fields(self):
        with TemporaryDirectory() as tmp:
            processor = FastqProcessor.__new__(FastqProcessor)
            processor.call_mode = "full"
            processor.threads_per_sample = 1
            processor.intermediate_dir = Path(tmp)
            processor.ploidy = 1
            processor.normalize_vcf = False
            processor.emit_all_sites = True
            processor.emit_gvcf = False
            processor.gvcf_min_dp = 10
            processor.ref_genome = Path(tmp) / "reference.fasta"
            processor.min_mapping_quality = 40
            processor.panel_min_base_quality = 20
            processor.clean_intermediates = False

            shell_commands = []
            processor._execute_shell = lambda command, _step: shell_commands.append(
                command
            )
            processor._execute = lambda _command, _step: None

            processor._call_variants(
                "sample",
                Path(tmp) / "sample.sorted.bam",
                Path(tmp) / "sample.vcf.gz",
            )

            self.assertEqual(len(shell_commands), 1)
            command = shell_commands[0]
            self.assertIn("-a FORMAT/DP,FORMAT/AD", command)
            self.assertIn("--min-BQ 20", command)
            self.assertIn("bcftools call -m", command)
            self.assertIn("-a GQ", command)
            self.assertNotIn("bcftools call -m -v", command)
            self.assertNotIn(" -g 10 ", command)


if __name__ == "__main__":
    unittest.main()
