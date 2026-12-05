"""Unit tests for the Tier 1A/1B GPU Verifier, CellGemma two-stage pipeline, and BoltzGen SDK."""

from __future__ import annotations

import importlib
import io
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from benchmarks.cellgemma_calibration import (
    CalibrationSample,
    compute_auroc,
    compute_brier_score,
    compute_precision_at_k,
    compute_spearman_rho,
    evaluate_calibration,
)
from boltz2_backend import (
    Boltz2VerifierBackend,
    VerifierDependencyError,
    _extract_confidence_metrics,
    build_boltz2_yaml,
)
from cellgemma_backend import (
    CELLGEMMA_PREAMBLE,
    build_cellgemma_prompt,
    parse_residual_gene_tokens,
    score_pathway_signature,
)
from ipsae import (
    compute_dunbrack_ipsae,
    compute_gravy,
    compute_solubility_index,
    read_pae_matrix_from_npz,
)
from signing import (
    canonical_manifest_bytes,
    derive_public_key_hex,
    ed25519_sign,
    ed25519_verify,
    generate_ed25519_keypair,
    sign_manifest,
    verify_manifest,
)
from targets_pdb import extract_chain_sequences_from_pdb
from tier1b_crosscheck import compute_ca_rmsd_angstrom, count_interchain_ca_clashes
from worker import (
    PerturbationItem,
    TargetSpec,
    TrackAPayload,
    TrackBPayload,
    compute_commit_hash,
    run_self_check,
)


def _make_npy_2d_float32(matrix: list[list[float]]) -> bytes:
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}"
    prefix_len = 10
    pad_len = (16 - ((prefix_len + len(header_dict) + 1) % 16)) % 16
    header_bytes = (header_dict + (" " * pad_len) + "\n").encode("latin1")
    buf = io.BytesIO()
    buf.write(b"\x93NUMPY")
    buf.write(struct.pack("<BBH", 1, 0, len(header_bytes)))
    buf.write(header_bytes)
    for row in matrix:
        for val in row:
            buf.write(struct.pack("<f", val))
    return buf.getvalue()


class TestTier1VerifierCore(unittest.TestCase):
    def test_dunbrack_ipsae_separates_tight_interface_from_nonbinder(self) -> None:
        tight_pae = [[1.2 for _ in range(140)] for _ in range(140)]
        tight_score = compute_dunbrack_ipsae(tight_pae, chain_a_len=80, chain_b_len=60)
        self.assertGreater(tight_score, 0.80)

        nonbinder_pae = [
            [1.0 if (i < 80 and j < 80) or (i >= 80 and j >= 80) else 25.0 for j in range(140)]
            for i in range(140)
        ]
        nonbinder_score = compute_dunbrack_ipsae(nonbinder_pae, chain_a_len=80, chain_b_len=60)
        self.assertEqual(nonbinder_score, 0.0)

    def test_npz_pae_reader_roundtrip(self) -> None:
        matrix = [[1.0, 2.5, 4.0], [2.5, 1.0, 3.5], [4.0, 3.5, 1.0]]
        npy_bytes = _make_npy_2d_float32(matrix)
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "pae_complex_model_0.npz"
            with zipfile.ZipFile(npz_path, "w") as zf:
                zf.writestr("pae.npy", npy_bytes)
            parsed = read_pae_matrix_from_npz(npz_path)
            self.assertEqual(len(parsed), 3)
            self.assertAlmostEqual(parsed[0][1], 2.5, places=4)
            self.assertAlmostEqual(parsed[2][0], 4.0, places=4)

    def test_pdb_chain_extraction_and_trim_range(self) -> None:
        sample_pdb = "\n".join(
            [
                "ATOM      1  CA  ALA A 309       1.000   1.000   1.000  1.00 20.00           C",
                "ATOM      2  CA  GLY A 310       2.000   1.000   1.000  1.00 20.00           C",
                "ATOM      3  CA  LYS A 311       3.000   1.000   1.000  1.00 20.00           C",
                "ATOM      4  CA  GLU A 312       4.000   1.000   1.000  1.00 20.00           C",
                "ATOM      5  CA  VAL B 310       5.000   1.000   1.000  1.00 20.00           C",
            ]
        )
        seqs = extract_chain_sequences_from_pdb(sample_pdb, target_chains="A", trim_range="310-312")
        self.assertEqual(seqs, {"A": "GKE"})

    def test_boltz2_yaml_builder_binder_and_enzyme(self) -> None:
        binder_yaml, t_len, b_len = build_boltz2_yaml(
            {"A": "MKLAVILG"}, "DKEARQVLST", "binder_design"
        )
        self.assertEqual(t_len, 8)
        self.assertEqual(b_len, 10)
        self.assertIn("id: A", binder_yaml)
        self.assertIn("id: B", binder_yaml)
        self.assertIn("msa: empty", binder_yaml)

        enzyme_yaml, ez_t_len, ez_b_len = build_boltz2_yaml({}, "MSQTVP", "enzyme_redesign")
        self.assertEqual(ez_t_len, 0)
        self.assertEqual(ez_b_len, 6)
        self.assertNotIn("id: B", enzyme_yaml)
        self.assertNotIn("msa: empty", enzyme_yaml)

    def test_cellgemma_two_stage_rigid_prompt_and_pathway_scoring(self) -> None:
        target = TargetSpec(
            id="t1",
            slug="cart-thyroid-sensitization",
            name="CAR-T Thyroid",
            track="cell_perturbation",
            cell_line="Anaplastic thyroid carcinoma",
        )
        payload = TrackBPayload(
            perturbations=(
                PerturbationItem(modality="small_molecule", identifier="Entinostat", dosage_um=1.5),
            )
        )
        prompt = build_cellgemma_prompt(target, payload)
        self.assertIn("<bos><|turn>user", prompt)
        self.assertIn(CELLGEMMA_PREAMBLE, prompt)
        self.assertIn("Source:", prompt)
        self.assertIn("Mean Global prediction:", prompt)
        self.assertTrue(prompt.endswith("<|turn>model\nTarget:"))

        pred = parse_residual_gene_tokens(
            "+B2M +HLA-A +TAP1 +CXCL10 +PSMB8 -TGFB1 -SNAI1 +ICAM1"
        )
        self.assertIn("B2M", pred.upregulated)
        self.assertIn("TGFB1", pred.downregulated)

        good_scores = score_pathway_signature(target, pred)
        self.assertGreater(good_scores["phenotype_shift_score"], 0.65)
        self.assertEqual(good_scores["viability_score"], 1.0)

        toxic_pred = parse_residual_gene_tokens("+DDIT3 +ATF4 +CASP3 +BAX -B2M -HLA-A")
        bad_scores = score_pathway_signature(target, toxic_pred)
        self.assertEqual(bad_scores["phenotype_shift_score"], 0.0)
        self.assertLess(bad_scores["viability_score"], 0.70)

    def test_cellgemma_calibration_benchmark_metrics_and_gate(self) -> None:
        good_samples = [
            CalibrationSample("p1", "l1000", True, 0.90, 0.88, 0.85),
            CalibrationSample("p2", "l1000", True, 0.75, 0.79, 0.80),
            CalibrationSample("p3", "l1000", True, 0.65, 0.68, 0.70),
            CalibrationSample("p4", "l1000", False, 0.20, 0.25, 0.20),
            CalibrationSample("p5", "l1000", False, 0.10, 0.15, 0.15),
            CalibrationSample("p6", "l1000", False, 0.05, 0.10, 0.10),
        ]
        self.assertEqual(
            compute_auroc(
                [s.ground_truth_hit for s in good_samples],
                [s.predicted_score for s in good_samples],
            ),
            1.0,
        )
        self.assertGreater(
            compute_spearman_rho(
                [s.ground_truth_shift for s in good_samples],
                [s.predicted_score for s in good_samples],
            ),
            0.95,
        )
        self.assertEqual(
            compute_precision_at_k(
                [s.ground_truth_hit for s in good_samples],
                [s.predicted_score for s in good_samples],
                k=3,
            ),
            1.0,
        )
        self.assertLess(
            compute_brier_score(
                [s.ground_truth_hit for s in good_samples],
                [s.predicted_prob for s in good_samples],
            ),
            0.10,
        )
        report = evaluate_calibration(good_samples, k=3)
        self.assertTrue(report.promotion_gate_passed)

        inverted = [
            CalibrationSample(
                s.perturbation_id,
                s.dataset,
                s.ground_truth_hit,
                s.ground_truth_shift,
                1.0 - s.predicted_score,
                1.0 - s.predicted_prob,
            )
            for s in good_samples
        ]
        bad_report = evaluate_calibration(inverted, k=3)
        self.assertFalse(bad_report.promotion_gate_passed)
        self.assertGreaterEqual(len(bad_report.gate_reasons), 2)

    def test_tier1b_openmm_geometry_helpers(self) -> None:
        pts = [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0)]
        rmsd_zero = compute_ca_rmsd_angstrom(pts, pts)
        self.assertEqual(rmsd_zero, 0.0)
        rmsd_one = compute_ca_rmsd_angstrom([(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)])
        self.assertEqual(rmsd_one, 1.0)
        clashes = count_interchain_ca_clashes(
            [("A", 0.0, 0.0, 0.0), ("B", 1.5, 0.0, 0.0), ("B", 12.0, 0.0, 0.0)]
        )
        self.assertEqual(clashes, 1)

    def test_never_fabricates_scores_when_boltz_missing(self) -> None:
        backend = Boltz2VerifierBackend()
        if not backend.is_available():
            target = TargetSpec(
                id="t2",
                slug="egfr-ecd",
                name="EGFR",
                track="binder_design",
                pdb_id="1YY9",
                target_chains="A",
            )
            with self.assertRaises(VerifierDependencyError):
                backend.score_sequence(target, TrackAPayload(sequence="MKLAVILGDKEARQVL"))

    def test_biophysics_and_commit_hash_self_check(self) -> None:
        self.assertLess(compute_gravy("DKEERQKNDS"), 0.0)
        self.assertGreater(compute_solubility_index("DKEERQKNDSSTQ"), 0.80)
        h1 = compute_commit_hash({"b": 2, "a": 1}, "salt", "cid")
        h2 = compute_commit_hash({"a": 1, "b": 2}, "salt", "cid")
        self.assertEqual(h1, h2)
        summary = run_self_check()
        self.assertEqual(summary["self_test"], "ok")

    def test_boltz2_fails_closed_without_pae_and_separates_enzyme_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "complex_model_0.cif").write_text("data_test\n# stub cif\n", encoding="utf-8")
            (p / "confidence_complex_model_0.json").write_text(
                '{"complex_plddt": 0.91, "iptm": 0.88, "ptm": 0.89}',
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                _extract_confidence_metrics(p, target_len=100, binder_len=70, track="binder_design")

            ipsae, iptm, plddt, ptm, _cif = _extract_confidence_metrics(
                p, target_len=0, binder_len=200, track="enzyme_redesign"
            )
            self.assertIsNone(ipsae)
            self.assertIsNone(iptm)
            self.assertAlmostEqual(plddt, 0.91, places=4)
            self.assertAlmostEqual(ptm, 0.89, places=4)

    def test_ed25519_rfc8032_vector_and_manifest_signing(self) -> None:
        seed = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
        expected_pub = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        expected_sig = (
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        self.assertEqual(derive_public_key_hex(seed), expected_pub)
        self.assertEqual(ed25519_sign(seed, b""), expected_sig)
        self.assertTrue(ed25519_verify(expected_pub, expected_sig, b""))

        priv, pub = generate_ed25519_keypair()
        manifest = {
            "submission_id": "abc",
            "verdict": "pass",
            "composite_score": 0.955,
            "metrics": {"ipsae": 0.0, "solubility": 1.0},
        }
        self.assertEqual(
            canonical_manifest_bytes({"score": 0.0, "solubility": 1.0, "ipsae": 0.951}),
            b'{"ipsae":0.951,"score":0,"solubility":1}',
        )
        sig = sign_manifest(priv, manifest)
        self.assertTrue(verify_manifest(pub, sig, manifest))
        tampered = {**manifest, "composite_score": 0.999}
        self.assertFalse(verify_manifest(pub, sig, tampered))

    def test_local_agent_novelty_and_boltzgen_spec(self) -> None:
        local_agent_dir = str(Path(__file__).resolve().parents[2] / "local-agent")
        if local_agent_dir not in sys.path:
            sys.path.insert(0, local_agent_dir)
        boltzgen_mod = importlib.import_module("boltzgen_designer")
        novelty_mod = importlib.import_module("novelty")
        known_controls = novelty_mod.KNOWN_EGFR_CONTROLS

        # Exact positive control MUST be rejected as non-novel
        ctrl_seq = known_controls["adaptyv_r1_bindcraft_pacesa_491nM"]
        res_dup = novelty_mod.check_sequence_novelty(
            ctrl_seq, known_controls, max_allowed_identity=0.70
        )
        self.assertFalse(res_dup.is_novel)
        self.assertEqual(res_dup.max_identity, 1.0)

        # Distinct novel de novo sequence MUST pass (<70% identity)
        novel_seq = "GSQWTYPHNFVDIRQKALEMSTGQWPYHNFRVDIKQALEMSTGQWPYHNFRVDIKQALEM"
        res_nov = novelty_mod.check_sequence_novelty(
            novel_seq, known_controls, max_allowed_identity=0.70
        )
        self.assertTrue(res_nov.is_novel)
        self.assertLess(res_nov.max_identity, 0.70)

        indices = boltzgen_mod.map_hotspots_to_trimmed_indices(
            ["D355", "Q408"], list(range(310, 520))
        )
        self.assertEqual(indices, [46, 99])
        yaml_spec = boltzgen_mod.build_boltzgen_design_yaml("target.pdb", "A", 60, 90, indices)
        self.assertIn("sequence: 60..90", yaml_spec)
        self.assertIn('binding: "46,99"', yaml_spec)

        # BoltzGen 0.3.2 re-letters Entity 0 (binder) -> chain A, Entity 1 (target) -> chain B
        cif_ab = "\n".join(
            [
                "data_model",
                "loop_",
                "_atom_site.group_PDB",
                "_atom_site.id",
                "_atom_site.label_comp_id",
                "_atom_site.label_asym_id",
                "_atom_site.label_seq_id",
                "_atom_site.auth_asym_id",
                "ATOM 1 ALA A 1 A",
                "ATOM 2 ALA A 1 A",
                "ATOM 3 LEU A 2 A",
                "ATOM 4 GLU A 3 A",
                "ATOM 5 ARG B 1 B",
                "ATOM 6 LYS B 2 B",
                "#",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "binder_spec.cif").write_text(cif_ab, encoding="utf-8")
            raw_dir = root / "intermediate_designs"
            inv_dir = root / "intermediate_designs_inverse_folded"
            raw_dir.mkdir()
            inv_dir.mkdir()
            (raw_dir / "binder_spec_0.cif").write_text(cif_ab, encoding="utf-8")
            inv_cif = inv_dir / "binder_spec_0.cif"
            inv_cif.write_text(cif_ab, encoding="utf-8")

            selected = boltzgen_mod._select_design_cifs(root, "binder_spec")
            self.assertEqual(selected, [inv_cif])
            self.assertEqual(
                boltzgen_mod.extract_designed_sequence_from_cif(inv_cif),
                "ALE",
            )
            self.assertIsNone(boltzgen_mod.extract_chain_sequence_from_cif(inv_cif, chain_id="G"))
            self.assertEqual(
                boltzgen_mod.extract_chain_sequence_from_cif(inv_cif, chain_id="B"),
                "RK",
            )


if __name__ == "__main__":
    unittest.main()
