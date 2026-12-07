"""Unit tests for the Tier 1C In-Silico Developability & Immunogenicity Gate (Apache-2.0)."""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

import daemon
from signing import generate_ed25519_keypair, verify_manifest
from tier1c_developability import (
    TIER1C_DISCLAIMER,
    compute_hydrophobic_patches,
    compute_mhc2_anchor_clusters,
    compute_net_charge,
    estimate_isoelectric_point,
    evaluate_tier1c_developability,
)
from worker import (
    DigitalTwinRouter,
    PerturbationItem,
    TargetSpec,
    TrackAPayload,
    TrackBPayload,
    VerificationMetrics,
    VerificationOutcome,
)

CLEAN_SOLUBLE_BINDER = (
    "SEQLKDAIRTVEHQALKEAFQSPDTKLREAVQYIHGEALQKDTRVSEFLKQAPEDLRTAVQHE"
)


class _StubTrackABackend:
    def __init__(self, status: str = "verified") -> None:
        self._status = status

    def score_sequence(
        self,
        target: TargetSpec,
        payload: TrackAPayload,
    ) -> VerificationOutcome:
        is_verified = self._status == "verified"
        return VerificationOutcome(
            status="verified" if is_verified else "graveyard",
            metrics=VerificationMetrics(
                ipsae=0.84 if is_verified else 0.31,
                iptm=0.82 if is_verified else 0.28,
                plddt=0.91 if is_verified else 0.62,
                ptm=0.88 if is_verified else 0.55,
                solubility=0.86,
                gravy=-0.52,
                model_reference="boltz2-mit-tier1-v1",
                calibration_status="single_model_structure_prediction",
            ),
            composite_score=0.85 if is_verified else 0.38,
            failure_tags=() if is_verified else ("low_ipsae",),
            failure_summary=None if is_verified else "Low ipSAE",
        )


class _StubTrackBBackend:
    def score_perturbation(
        self,
        target: TargetSpec,
        payload: TrackBPayload,
    ) -> VerificationOutcome:
        return VerificationOutcome(
            status="verified",
            metrics=VerificationMetrics(
                phenotype_shift_score=0.80,
                viability_score=0.95,
                confidence=0.88,
                model_reference="google/cellgemma-e4b",
            ),
            composite_score=0.86,
        )


class TestTier1CDevelopability(unittest.TestCase):
    def test_clean_soluble_binder_passes_with_high_score(self) -> None:
        result = evaluate_tier1c_developability(CLEAN_SOLUBLE_BINDER)
        self.assertTrue(result["developability_pass"])
        self.assertGreaterEqual(result["developability_score"], 0.85)
        self.assertEqual(result["developability_flags"], [])
        self.assertEqual(result["sequence_length"], len(CLEAN_SOLUBLE_BINDER))
        self.assertEqual(result["unpaired_cysteine_count"], 0)
        self.assertEqual(result["deamidation_motif_count"], 0)
        self.assertEqual(result["isomerization_motif_count"], 0)
        self.assertEqual(result["dibasic_cleavage_motif_count"], 0)
        self.assertEqual(result["tier1c_disclaimer"], TIER1C_DISCLAIMER)
        self.assertIn("heuristics", result["tier1c_disclaimer"].lower())
        self.assertIn("not clinical", result["tier1c_disclaimer"].lower())

        # Even cysteine pair (potential disulfide) should NOT flag unpaired cysteine
        paired_cys = "C" + CLEAN_SOLUBLE_BINDER + "C"
        paired_res = evaluate_tier1c_developability(paired_cys)
        self.assertEqual(paired_res["cysteine_count"], 2)
        self.assertEqual(paired_res["unpaired_cysteine_count"], 0)
        self.assertNotIn("unpaired_cysteine_liability", paired_res["developability_flags"])

    def test_sticky_aggregation_prone_design_fails(self) -> None:
        # Two separated sticky 9-mer hydrophobic patches inside an otherwise hydrophilic chain
        sticky_seq = (
            "SEQLKDAIRTVE"
            "IVLFVLIVL"
            "EHQALKEAFQSPDTKLREAV"
            "VLIFVLIFV"
            "GEALQKDTRVSEFLKQA"
        )
        peak, patch_count, window_count = compute_hydrophobic_patches(sticky_seq)
        self.assertGreater(peak, 3.5)
        self.assertEqual(patch_count, 2)
        self.assertGreaterEqual(window_count, 6)

        res = evaluate_tier1c_developability(sticky_seq)
        self.assertFalse(res["developability_pass"])
        self.assertLess(res["developability_score"], 0.60)
        self.assertIn("high_hydrophobic_patch_peak", res["developability_flags"])
        self.assertIn("multiple_sticky_hydrophobic_patches", res["developability_flags"])

        # Uniformly greasy polypeptide triggers high overall hydrophobicity too
        greasy_seq = "IVLFVLIVLFVLIVLFVLIVLFVL"
        greasy_res = evaluate_tier1c_developability(greasy_seq)
        self.assertFalse(greasy_res["developability_pass"])
        self.assertIn("high_overall_hydrophobicity", greasy_res["developability_flags"])

    def test_chemical_degradation_and_unpaired_cys_liabilities(self) -> None:
        # Contains NG, NS, NT (deamidation), DG, DS (isomerization), unpaired C, RR/KR/KK, high M/W
        liable_seq = "AEQLNGTVNSDGLKNTDSRRKRAMWMCMWMWKKAELQTVMW"
        res = evaluate_tier1c_developability(liable_seq)

        self.assertEqual(res["deamidation_motifs"], {"NG": 1, "NS": 1, "NT": 1})
        self.assertEqual(res["deamidation_motif_count"], 3)
        self.assertEqual(res["isomerization_motifs"], {"DG": 1, "DS": 1})
        self.assertEqual(res["isomerization_motif_count"], 2)
        self.assertEqual(res["cysteine_count"], 1)
        self.assertEqual(res["unpaired_cysteine_count"], 1)
        self.assertGreaterEqual(res["dibasic_cleavage_motif_count"], 3)
        self.assertGreater(res["oxidation_mw_density"], 0.08)

        flags = res["developability_flags"]
        self.assertIn("deamidation_liability", flags)
        self.assertIn("aspartate_isomerization_liability", flags)
        self.assertIn("high_oxidation_liability", flags)
        self.assertIn("unpaired_cysteine_liability", flags)
        self.assertIn("dibasic_protease_cleavage_risk", flags)
        self.assertFalse(res["developability_pass"])
        self.assertLess(res["developability_score"], 0.60)

    def test_charge_pi_and_solubility_viscosity_flags(self) -> None:
        # Strongly basic poly-Arg/Lys binder -> high pI and positive charge risk
        basic_seq = "ARKLREKTRKAEKLRQKVRKEALRKQTRKAEKLR"
        basic_res = evaluate_tier1c_developability(basic_seq)
        self.assertGreater(basic_res["net_charge_ph74"], 10.0)
        self.assertGreater(basic_res["estimated_pi"], 10.0)
        self.assertIn("high_positive_charge_polyreactivity_risk", basic_res["developability_flags"])

        # Strongly acidic poly-Asp/Glu binder -> low pI and negative viscosity risk
        acidic_seq = "ADEQLEDTEAQEDLEAQEDTEADLEAQEDTEADLEAQE"
        acidic_res = evaluate_tier1c_developability(acidic_seq)
        self.assertLess(acidic_res["net_charge_ph74"], -12.0)
        self.assertLess(acidic_res["estimated_pi"], 4.5)
        self.assertIn("high_negative_charge_viscosity_risk", acidic_res["developability_flags"])

        # Near-neutral pI around 7.4 -> near_neutral_pi_solubility_risk
        # Equal K and D residues plus Histidines to balance N/C termini yields pI ~7.2–7.5
        neutral_seq = "KDAQSTGHVLPKDAQSTGHVLPKDAQSTGHVHLP"
        pi_val = estimate_isoelectric_point(neutral_seq)
        net_q = compute_net_charge(neutral_seq, ph=7.4)
        self.assertAlmostEqual(net_q, 0.0, delta=1.0)
        self.assertGreaterEqual(pi_val, 6.8)
        self.assertLessEqual(pi_val, 8.0)

        neutral_res = evaluate_tier1c_developability(neutral_seq)
        self.assertIn("near_neutral_pi_solubility_risk", neutral_res["developability_flags"])

    def test_complexity_and_mhc2_anchor_immunogenicity_triage(self) -> None:
        low_comp = "GSGSGSGSGSGSGSGSGSGS"
        low_res = evaluate_tier1c_developability(low_comp)
        self.assertIn("low_sequence_complexity", low_res["developability_flags"])
        self.assertLess(low_res["sequence_entropy_bits"], 2.6)

        homopoly = CLEAN_SOLUBLE_BINDER[:20] + "AAAAA" + CLEAN_SOLUBLE_BINDER[20:]
        homo_res = evaluate_tier1c_developability(homopoly)
        self.assertGreaterEqual(homo_res["max_homopolymer_run"], 5)
        self.assertIn("homopolymer_repeat_risk", homo_res["developability_flags"])

        # Dense aromatic/hydrophobic MHC-II P1/P9 anchor clusters
        anchor_rich = "FWILVYMLIFWILVYMLIFWILVYMLI"
        cluster_count, cluster_density = compute_mhc2_anchor_clusters(anchor_rich)
        self.assertGreater(cluster_count, 5)
        self.assertGreater(cluster_density, 0.5)
        anchor_res = evaluate_tier1c_developability(anchor_rich)
        self.assertIn("elevated_mhc2_anchor_cluster_risk", anchor_res["developability_flags"])
        self.assertFalse(anchor_res["developability_pass"])

    def test_edge_cases_empty_short_whitespace_noncanonical_and_determinism(self) -> None:
        empty = evaluate_tier1c_developability("")
        self.assertEqual(empty["sequence_length"], 0)
        self.assertEqual(empty["developability_score"], 0.0)
        self.assertFalse(empty["developability_pass"])
        self.assertIn("empty_sequence", empty["developability_flags"])
        self.assertEqual(empty["tier1c_disclaimer"], TIER1C_DISCLAIMER)

        ws_only = evaluate_tier1c_developability("   \n\t  ")
        self.assertFalse(ws_only["developability_pass"])
        self.assertIn("empty_sequence", ws_only["developability_flags"])

        # Short sequence (< 7 aa) should evaluate cleanly without index errors
        short_res = evaluate_tier1c_developability("GKE")
        self.assertEqual(short_res["sequence_length"], 3)
        self.assertGreaterEqual(short_res["developability_score"], 0.0)
        self.assertLessEqual(short_res["developability_score"], 1.0)

        # Lowercase + whitespace normalization produces identical results
        noisy = f"  {CLEAN_SOLUBLE_BINDER[:20].lower()}\n  {CLEAN_SOLUBLE_BINDER[20:].lower()} \t"
        self.assertEqual(
            evaluate_tier1c_developability(noisy),
            evaluate_tier1c_developability(CLEAN_SOLUBLE_BINDER),
        )

        # Non-canonical residues are flagged and fail developability_pass
        non_canon = CLEAN_SOLUBLE_BINDER + "X*Z"
        nc_res = evaluate_tier1c_developability(non_canon)
        self.assertEqual(nc_res["non_canonical_count"], 3)
        self.assertFalse(nc_res["developability_pass"])
        self.assertIn("non_canonical_residues", nc_res["developability_flags"])

    def test_worker_router_attaches_tier1c_only_on_track_a_passing_verdicts(self) -> None:
        target_a = TargetSpec(
            id="t1",
            slug="egfr-ecd",
            name="EGFR",
            track="binder_design",
            pdb_id="1YY9",
            target_chains="A",
        )
        target_b = TargetSpec(
            id="t2",
            slug="cart-thyroid",
            name="CAR-T Thyroid",
            track="cell_perturbation",
        )

        # Passing Track A verdict gets tier1c_developability attached without altering score
        pass_router = DigitalTwinRouter(
            track_a_backend=_StubTrackABackend("verified"),
            track_b_backend=_StubTrackBBackend(),
        )
        out_pass = pass_router.verify(target_a, TrackAPayload(sequence=CLEAN_SOLUBLE_BINDER))
        self.assertEqual(out_pass.status, "verified")
        self.assertEqual(out_pass.composite_score, 0.85)
        self.assertIsNotNone(out_pass.metrics.tier1c_developability)
        metrics_dict = out_pass.metrics.to_dict()
        self.assertIn("tier1c_developability", metrics_dict)
        self.assertTrue(metrics_dict["tier1c_developability"]["developability_pass"])

        # Failing Track A verdict does NOT attach tier1c_developability
        fail_router = DigitalTwinRouter(
            track_a_backend=_StubTrackABackend("graveyard"),
            track_b_backend=_StubTrackBBackend(),
        )
        out_fail = fail_router.verify(target_a, TrackAPayload(sequence=CLEAN_SOLUBLE_BINDER))
        self.assertEqual(out_fail.status, "graveyard")
        self.assertIsNone(out_fail.metrics.tier1c_developability)
        self.assertNotIn("tier1c_developability", out_fail.metrics.to_dict())

        # Track B verdict does NOT attach tier1c_developability
        out_b = pass_router.verify(
            target_b,
            TrackBPayload(
                perturbations=(
                    PerturbationItem(modality="small_molecule", identifier="Entinostat"),
                )
            ),
        )
        self.assertEqual(out_b.status, "verified")
        self.assertIsNone(out_b.metrics.tier1c_developability)

    def test_daemon_process_batch_attaches_tier1c_and_preserves_ed25519_manifest(self) -> None:
        priv_hex, pub_hex = generate_ed25519_keypair()
        posted_bodies: list[dict[str, Any]] = []

        def _fake_post_bridge(
            bridge_url: str,
            secret: str,
            body: dict[str, Any],
        ) -> dict[str, Any]:
            posted_bodies.append(body)
            if body["action"] == "claim_tier0_batch":
                return {
                    "jobs": [
                        {
                            "submission_id": "11111111-1111-4111-8111-111111111111",
                            "target_id": "22222222-2222-4222-8222-222222222222",
                            "target_slug": "egfr-ecd",
                            "target_name": "EGFR ECD",
                            "target_track": "binder_design",
                            "pdb_id": "1YY9",
                            "target_chains": "A",
                            "payload": {"sequence": CLEAN_SOLUBLE_BINDER},
                        }
                    ]
                }
            return {"signature_verified": True, "result": {"ok": True}}

        stub_router = DigitalTwinRouter(
            track_a_backend=_StubTrackABackend("verified"),
            track_b_backend=_StubTrackBBackend(),
        )

        with (
            patch.object(daemon, "_post_bridge", side_effect=_fake_post_bridge),
            patch.object(daemon, "build_default_router", return_value=stub_router),
        ):
            count = daemon.process_batch(
                bridge_url="https://example.invalid/api/v1/verifier/tier1",
                secret="uc_worker_test",
                worker_label="unit-test-worker",
                signing_private_key_hex=priv_hex,
                enable_openmm_tier1b=False,
            )

        self.assertEqual(count, 1)
        verdict_calls = [b for b in posted_bodies if b.get("action") == "submit_tier1_verdict"]
        self.assertEqual(len(verdict_calls), 1)
        verdict_body = verdict_calls[0]

        self.assertEqual(verdict_body["verdict"], "pass")
        self.assertEqual(verdict_body["composite_score"], 0.85)
        self.assertIn("tier1c_developability", verdict_body["metrics"])
        self.assertTrue(verdict_body["metrics"]["tier1c_developability"]["developability_pass"])

        manifest = verdict_body["manifest_json"]
        sig_hex = verdict_body["manifest_signature_hex"]
        self.assertIn("tier1c_developability", manifest["metrics"])
        self.assertTrue(verify_manifest(pub_hex, sig_hex, manifest))


if __name__ == "__main__":
    unittest.main()
