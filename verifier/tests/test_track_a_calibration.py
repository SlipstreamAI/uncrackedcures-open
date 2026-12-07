"""Unit tests for Track A multi-oracle and wet-lab calibration harness (Apache-2.0)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.track_a_calibration import (
    TrackACalibrationSample,
    evaluate_track_a_calibration,
    load_track_a_samples_jsonl,
)


class TestTrackACalibration(unittest.TestCase):
    def test_cross_oracle_and_wetlab_calibration_metrics(self) -> None:
        samples = [
            TrackACalibrationSample(
                submission_id="sub-1",
                target_slug="egfr-ecd",
                boltz2_ipsae=0.84,
                boltz2_passed=True,
                openmm_passed=True,
                chai1_iptm=0.82,
                wetlab_hit=True,
                wetlab_kd_nm=5.0,
                parent_score=0.41,
            ),
            TrackACalibrationSample(
                submission_id="sub-2",
                target_slug="egfr-ecd",
                boltz2_ipsae=0.76,
                boltz2_passed=True,
                openmm_passed=False,  # reward-hack / steric clash caught by OpenMM
                chai1_iptm=0.69,
                wetlab_hit=True,
                wetlab_kd_nm=45.0,
            ),
            TrackACalibrationSample(
                submission_id="sub-3",
                target_slug="petase-enzyme",
                boltz2_ipsae=0.42,
                boltz2_passed=False,
                openmm_passed=False,
                chai1_iptm=0.38,
                wetlab_hit=False,
                wetlab_kd_nm=5000.0,
            ),
        ]

        report = evaluate_track_a_calibration(samples, k=2)
        self.assertEqual(report.sample_count, 3)
        self.assertEqual(report.targets_covered, 2)
        self.assertEqual(report.openmm_checked_count, 3)
        self.assertAlmostEqual(report.openmm_agreement_rate or 0.0, 0.6667, places=4)
        self.assertEqual(report.reward_hack_flag_count, 1)
        self.assertEqual(report.chai1_paired_count, 3)
        self.assertEqual(report.chai1_spearman_rho, 1.0)
        self.assertEqual(report.wetlab_evaluated_count, 3)
        self.assertEqual(report.wetlab_hit_count, 2)
        self.assertEqual(report.wetlab_auroc, 1.0)
        self.assertEqual(report.wetlab_spearman_rho, 1.0)
        self.assertEqual(report.wetlab_precision_at_k, 1.0)
        self.assertEqual(report.rescue_pair_count, 1)
        self.assertAlmostEqual(report.avg_rescue_delta or 0.0, 0.43, places=4)

    def test_load_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "eval.jsonl"
            row = {
                "submission_id": "sub-10",
                "target_slug": "egfr-ecd",
                "boltz2_ipsae": 0.79,
                "boltz2_passed": True,
                "openmm_passed": True,
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = load_track_a_samples_jsonl(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].submission_id, "sub-10")
            self.assertTrue(loaded[0].openmm_passed)


if __name__ == "__main__":
    unittest.main()
