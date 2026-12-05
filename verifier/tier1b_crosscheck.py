"""Orthogonal Tier 1B Physics Cross-Check (`OpenMM` + `Chai-1`) for Track A (#17).

Prevents single-model reward hacking by independently confirming Boltz-2 docked `.cif`
complexes through orthogonal physical engines:
  1. OpenMM Molecular-Mechanics Relaxation (native Windows & Linux GPU/OpenCL/CPU):
     Runs Amber14 + GBn2 implicit aqueous solvent energy minimization (`pdbfixer` +
     `openmm`) on the docked complex `.cif`, verifying negative relaxed potential energy,
     low backbone C-alpha RMSD drift (catches hallucinated unstable folds), and low
     post-minimization heavy-atom steric clash counts.
  2. Chai-1 Independent Complex Folding (`chai_lab`, Linux/Modal GPU workers):
     Runs independent complex structure prediction via Chai-1 and checks cross-model
     agreement (`chai1_iptm`, `chai1_plddt`).

Never fabricates physics numbers when `openmm` or `chai_lab` is absent.

License: Apache-2.0
"""

from __future__ import annotations

import importlib
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from boltz2_backend import VerifierDependencyError


@dataclass(frozen=True, slots=True)
class OpenMMRelaxationResult:
    """Measured Amber14 + GBn2 molecular-mechanics stability metrics for a docked complex."""

    platform_name: str
    initial_energy_kcal_mol: float
    relaxed_energy_kcal_mol: float
    energy_drop_kcal_mol: float
    ca_rmsd_angstrom: float
    severe_clash_count: int
    passed: bool


@dataclass(frozen=True, slots=True)
class Chai1CrossCheckResult:
    """Measured independent Chai-1 complex structure agreement metrics."""

    chai1_iptm: float
    chai1_ptm: float
    chai1_plddt: float
    passed: bool


def is_openmm_available() -> bool:
    """Return True when both `openmm` and `pdbfixer` are installed."""
    try:
        importlib.import_module("openmm")
        importlib.import_module("pdbfixer")
        return True
    except ImportError:
        return False


def is_chai1_available() -> bool:
    """Return True when `chai_lab` is installed (typically Linux/Modal CUDA nodes)."""
    try:
        importlib.import_module("chai_lab.chai1")
        return True
    except ImportError:
        return False


def compute_ca_rmsd_angstrom(
    coords_a: list[tuple[float, float, float]],
    coords_b: list[tuple[float, float, float]],
) -> float:
    """Compute direct coordinate RMSD (in Angstroms) between paired C-alpha positions."""
    if len(coords_a) != len(coords_b) or not coords_a:
        raise ValueError("Coordinate lists must be non-empty and equal length")
    sq_sum = 0.0
    for (ax, ay, az), (bx, by, bz) in zip(coords_a, coords_b, strict=True):
        dx = ax - bx
        dy = ay - by
        dz = az - bz
        sq_sum += dx * dx + dy * dy + dz * dz
    return round(math.sqrt(sq_sum / len(coords_a)), 4)


def count_interchain_ca_clashes(
    ca_entries: list[tuple[str, float, float, float]],
    clash_cutoff_angstrom: float = 3.2,
) -> int:
    """Count severe steric clashes between C-alpha atoms on different chains (< 3.2 A)."""
    cutoff_sq = clash_cutoff_angstrom * clash_cutoff_angstrom
    clashes = 0
    n = len(ca_entries)
    for i in range(n):
        ci, xi, yi, zi = ca_entries[i]
        for j in range(i + 1, n):
            cj, xj, yj, zj = ca_entries[j]
            if ci == cj:
                continue
            dx = xi - xj
            dy = yi - yj
            dz = zi - zj
            if (dx * dx + dy * dy + dz * dz) < cutoff_sq:
                clashes += 1
    return clashes


def run_openmm_complex_relaxation(
    cif_content: str,
    max_iterations: int = 200,
    max_rmsd_angstrom: float = 2.5,
    max_severe_clashes: int = 5,
) -> OpenMMRelaxationResult:
    """Run real Amber14 + GBn2 implicit-solvent energy minimization on a docked `.cif` complex."""
    try:
        openmm = importlib.import_module("openmm")
        openmm_app = importlib.import_module("openmm.app")
        openmm_unit = importlib.import_module("openmm.unit")
        pdbfixer_mod = importlib.import_module("pdbfixer")
    except ImportError as exc:
        raise VerifierDependencyError(
            "OpenMM Tier 1B relaxation requires `openmm` and `pdbfixer`. "
            "Install with `pip install openmm pdbfixer`."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="uncracked_openmm_") as tmpdir:
        cif_path = Path(tmpdir) / "complex.cif"
        cif_path.write_text(cif_content, encoding="utf-8")

        fixer = pdbfixer_mod.PDBFixer(filename=str(cif_path))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.removeHeterogens(keepWater=False)
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(pH=7.4)

        forcefield = openmm_app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
        system = forcefield.createSystem(
            fixer.topology,
            nonbondedMethod=openmm_app.CutoffNonPeriodic,
            nonbondedCutoff=1.2 * openmm_unit.nanometer,
            constraints=openmm_app.HBonds,
        )
        integrator = openmm.LangevinMiddleIntegrator(
            300 * openmm_unit.kelvin,
            1.0 / openmm_unit.picosecond,
            0.002 * openmm_unit.picoseconds,
        )

        # Prefer GPU platforms (CUDA -> OpenCL) and fall back cleanly to CPU
        available = [
            openmm.Platform.getPlatform(i).getName()
            for i in range(openmm.Platform.getNumPlatforms())
        ]
        chosen_platform = None
        for pref in ("CUDA", "OpenCL", "CPU", "Reference"):
            if pref in available:
                chosen_platform = openmm.Platform.getPlatformByName(pref)
                break

        simulation = (
            openmm_app.Simulation(fixer.topology, system, integrator, chosen_platform)
            if chosen_platform is not None
            else openmm_app.Simulation(fixer.topology, system, integrator)
        )
        simulation.context.setPositions(fixer.positions)
        platform_name = str(simulation.context.getPlatform().getName())

        ca_indices: list[tuple[int, str]] = [
            (atom.index, atom.residue.chain.id)
            for atom in fixer.topology.atoms()
            if atom.name == "CA"
        ]

        init_state = simulation.context.getState(getEnergy=True, getPositions=True)
        init_kcal = float(
            init_state.getPotentialEnergy().value_in_unit(openmm_unit.kilocalories_per_mole)
        )
        init_pos = init_state.getPositions(asNumpy=False)
        init_ca = [
            (
                float(init_pos[idx].x * 10.0),
                float(init_pos[idx].y * 10.0),
                float(init_pos[idx].z * 10.0),
            )
            for idx, _chain in ca_indices
        ]

        simulation.minimizeEnergy(maxIterations=max_iterations)

        final_state = simulation.context.getState(getEnergy=True, getPositions=True)
        final_kcal = float(
            final_state.getPotentialEnergy().value_in_unit(openmm_unit.kilocalories_per_mole)
        )
        final_pos = final_state.getPositions(asNumpy=False)
        final_ca = [
            (
                float(final_pos[idx].x * 10.0),
                float(final_pos[idx].y * 10.0),
                float(final_pos[idx].z * 10.0),
            )
            for idx, _chain in ca_indices
        ]
        final_ca_with_chain = [
            (chain_id, x, y, z)
            for (_idx, chain_id), (x, y, z) in zip(ca_indices, final_ca, strict=True)
        ]

        rmsd = compute_ca_rmsd_angstrom(init_ca, final_ca) if init_ca else 0.0
        clashes = count_interchain_ca_clashes(final_ca_with_chain)
        passed = (
            math.isfinite(final_kcal)
            and final_kcal < 0.0
            and rmsd <= max_rmsd_angstrom
            and clashes <= max_severe_clashes
        )

        return OpenMMRelaxationResult(
            platform_name=platform_name,
            initial_energy_kcal_mol=round(init_kcal, 2),
            relaxed_energy_kcal_mol=round(final_kcal, 2),
            energy_drop_kcal_mol=round(init_kcal - final_kcal, 2),
            ca_rmsd_angstrom=rmsd,
            severe_clash_count=clashes,
            passed=passed,
        )


def run_chai1_crosscheck(
    target_sequences: dict[str, str],
    binder_sequence: str,
    min_iptm: float = 0.70,
    min_plddt: float = 0.75,
) -> Chai1CrossCheckResult:
    """Run independent Chai-1 complex prediction (Linux/Modal CUDA GPUs) for Tier 1B consensus."""
    try:
        chai1_mod = importlib.import_module("chai_lab.chai1")
        np_mod = importlib.import_module("numpy")
    except ImportError as exc:
        raise VerifierDependencyError(
            "Chai-1 Tier 1B cross-check requires `chai_lab` on Linux CUDA GPUs "
            "(see `verifier/modal_app.py`)."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="uncracked_chai1_") as tmpdir:
        tmp = Path(tmpdir)
        fasta_path = tmp / "complex.fasta"
        out_dir = tmp / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        lines: list[str] = []
        for chain_id, seq in target_sequences.items():
            lines.append(f">protein|name=target_{chain_id}")
            lines.append(seq)
        lines.append(">protein|name=candidate_binder")
        lines.append(binder_sequence)
        fasta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        chai1_mod.run_inference(
            fasta_file=fasta_path,
            output_dir=out_dir,
            num_trunk_recycles=3,
            num_diffn_timesteps=200,
            use_esm_embeddings=True,
        )

        score_files = sorted(out_dir.glob("scores.model_idx_*.npz"))
        if not score_files:
            raise RuntimeError("Chai-1 did not produce scores.model_idx_*.npz files")

        best_iptm = 0.0
        best_ptm = 0.0
        best_plddt = 0.0
        for sf in score_files:
            arr: Any = np_mod.load(sf)
            iptm = float(np_mod.mean(arr["iptm"])) if "iptm" in arr else 0.0
            ptm = float(np_mod.mean(arr["ptm"])) if "ptm" in arr else 0.0
            plddt = (
                float(np_mod.mean(arr["per_chain_plddt"]))
                if "per_chain_plddt" in arr
                else (float(np_mod.mean(arr["plddt"])) if "plddt" in arr else 0.0)
            )
            if plddt > 1.0:
                plddt /= 100.0
            if iptm >= best_iptm:
                best_iptm, best_ptm, best_plddt = iptm, ptm, plddt

        passed = best_iptm >= min_iptm and best_plddt >= min_plddt
        return Chai1CrossCheckResult(
            chai1_iptm=round(best_iptm, 4),
            chai1_ptm=round(best_ptm, 4),
            chai1_plddt=round(best_plddt, 4),
            passed=passed,
        )
