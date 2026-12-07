"""Real Boltz-2 (MIT) Tier 1 GPU Physics Verifier for Track A.

Replaces all heuristic stubs with real 3D complex structure prediction via Boltz-2:
- Downloads experimental RCSB PDB target chain sequence(s) and trims to target epitope
- Generates Boltz-2 v2 complex YAML (target chains + designed binder, or single-chain enzyme)
- Invokes `boltz predict` on NVIDIA GPU (or Modal cloud GPU)
- Computes real Dunbrack ipSAE from Boltz-2's `pae_*.npz` + reads `confidence_*.json`
- Returns the real docked `.cif` artifact and its SHA-256 hash for Supabase Storage upload
- Never fabricates physics scores if Boltz-2 is not installed

License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ipsae import (
    compute_dunbrack_ipsae,
    compute_gravy,
    compute_plddt_from_npz,
    compute_solubility_index,
    read_pae_matrix_from_npz,
)
from targets_pdb import fetch_target_chain_sequences

if TYPE_CHECKING:
    from worker import TargetSpec, TrackAPayload, VerificationOutcome


class VerifierDependencyError(RuntimeError):
    """Raised when required GPU physics model packages (boltz / cellgemma) are not installed."""


@dataclass(frozen=True, slots=True)
class Boltz2Config:
    """Runtime parameters for Boltz-2 complex folding."""

    recycling_steps: int = 3
    sampling_steps: int = 200
    diffusion_samples: int = 1
    use_msa_server: bool = True
    accelerator: str = "gpu"
    cache_dir: str | None = None
    timeout_seconds: int = 900
    max_target_residues: int = 1200
    verifier_version: str = "boltz2-mit-tier1-v1"


def build_boltz2_yaml(
    target_chain_seqs: dict[str, str],
    candidate_sequence: str,
    track: str,
    cached_msa_paths: dict[str, Path] | None = None,
) -> tuple[str, int, int]:
    """Build a Boltz-2 v2 YAML input specification.

    Returns:
        (yaml_text, total_target_length, binder_length)
    """
    lines: list[str] = ["version: 1", "sequences:"]
    clean_candidate = candidate_sequence.strip().upper()

    if track == "enzyme_redesign":
        lines.extend(
            [
                "  - protein:",
                "      id: A",
                f"      sequence: {clean_candidate}",
            ]
        )
        return "\n".join(lines) + "\n", 0, len(clean_candidate)

    used_ids: set[str] = set()
    total_target_len = 0
    for idx, (_orig_chain, seq) in enumerate(target_chain_seqs.items()):
        chain_letter = chr(ord("A") + idx)
        used_ids.add(chain_letter)
        total_target_len += len(seq)
        seq_hash = hashlib.sha256(seq.encode("utf-8")).hexdigest()[:24]
        cached_a3m = cached_msa_paths.get(seq_hash) if cached_msa_paths is not None else None
        msa_entry = (
            [f"      msa: {cached_a3m.as_posix()}"]
            if cached_a3m is not None and cached_a3m.is_file()
            else []
        )
        lines.extend(
            [
                "  - protein:",
                f"      id: {chain_letter}",
                f"      sequence: {seq}",
                *msa_entry,
            ]
        )

    binder_letter = next(
        chr(ord("A") + i) for i in range(26) if chr(ord("A") + i) not in used_ids
    )
    lines.extend(
        [
            "  - protein:",
            f"      id: {binder_letter}",
            f"      sequence: {clean_candidate}",
            "      msa: empty",
        ]
    )
    return "\n".join(lines) + "\n", total_target_len, len(clean_candidate)


def _find_boltz_cli() -> list[str]:
    boltz_bin = shutil.which("boltz")
    if boltz_bin is not None and boltz_bin != "":
        return [boltz_bin]
    raise VerifierDependencyError(
        "Boltz-2 (`boltz` CLI) is not installed in this environment. "
        "Install with `uv pip install boltz` on a CUDA GPU machine "
        "or deploy `verifier/modal_app.py`."
    )


def _compute_checkpoint_sha256(cache_dir: str | None) -> str | None:
    """Compute SHA-256 digest of the pinned local Boltz-2 weights checkpoint when present."""
    root = (
        Path(cache_dir)
        if cache_dir is not None and cache_dir != ""
        else Path.home() / ".boltz"
    )
    ckpt = root / "boltz2_conf.ckpt"
    if not ckpt.is_file():
        return None
    digest = hashlib.sha256()
    with ckpt.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _extract_confidence_metrics(
    pred_dir: Path,
    target_len: int,
    binder_len: int,
    track: str,
) -> tuple[float | None, float | None, float, float, Path]:
    """Parse real Boltz-2 output artifacts (`confidence_*.json`, `pae_*.npz`, `*.cif`).

    Scientific integrity rules:
    - For `binder_design`, fails closed if `pae_*.npz` is absent (never fabricates
      an ipSAE proxy from ipTM).
    - For single-chain `enzyme_redesign`, leaves `ipsae` and `iptm` as `None`
      rather than overloading interface fields with global `ptm`.
    """
    cif_files = sorted(pred_dir.rglob("*.cif"))
    if not cif_files:
        raise RuntimeError(f"Boltz-2 completed without producing a .cif structure in {pred_dir}")
    cif_path = cif_files[0]

    conf_files = sorted(pred_dir.rglob("confidence_*.json"))
    if not conf_files:
        raise RuntimeError(f"Boltz-2 completed without producing confidence_*.json in {pred_dir}")
    conf_data = json.loads(conf_files[0].read_text(encoding="utf-8"))

    plddt = float(conf_data.get("complex_plddt", conf_data.get("plddt", 0.0)))
    if plddt > 1.0:
        plddt /= 100.0
    ptm = float(conf_data.get("ptm", plddt))

    if plddt <= 0.0:
        plddt_files = sorted(pred_dir.rglob("plddt_*.npz"))
        if plddt_files:
            parsed_plddt = compute_plddt_from_npz(plddt_files[0])
            if parsed_plddt is not None:
                plddt = parsed_plddt

    if track == "enzyme_redesign":
        return (
            None,
            None,
            round(max(0.0, min(1.0, plddt)), 4),
            round(max(0.0, min(1.0, ptm)), 4),
            cif_path,
        )

    iptm_raw = conf_data.get("iptm", conf_data.get("protein_iptm"))
    if iptm_raw is None:
        raise RuntimeError("Boltz-2 confidence output is missing iptm for multi-chain binder")
    iptm = float(iptm_raw)

    pae_files = sorted(pred_dir.rglob("pae_*.npz"))
    if not pae_files or target_len <= 0 or binder_len <= 0:
        raise RuntimeError(
            "Boltz-2 did not output pae_*.npz required to compute true Dunbrack ipSAE; "
            "failing closed instead of substituting an uncalibrated proxy."
        )
    pae_matrix = read_pae_matrix_from_npz(pae_files[0])
    ipsae = compute_dunbrack_ipsae(pae_matrix, target_len, binder_len, pae_cutoff=10.0)

    return (
        round(max(0.0, min(1.0, ipsae)), 4),
        round(max(0.0, min(1.0, iptm)), 4),
        round(max(0.0, min(1.0, plddt)), 4),
        round(max(0.0, min(1.0, ptm)), 4),
        cif_path,
    )


class Boltz2VerifierBackend:
    """Real Tier 1 Track A GPU Physics Verifier backed by Boltz-2 (MIT license)."""

    def __init__(self, config: Boltz2Config | None = None) -> None:
        self.config = config or Boltz2Config()
        self._cached_weights_sha256: str | None = None

    def is_available(self) -> bool:
        return shutil.which("boltz") is not None

    def score_sequence(
        self,
        target: TargetSpec,
        payload: TrackAPayload,
    ) -> VerificationOutcome:
        from worker import VerificationMetrics, VerificationOutcome

        cmd_prefix = _find_boltz_cli()

        target_seqs: dict[str, str] = {}
        if target.track != "enzyme_redesign":
            if target.pdb_id is None or target.pdb_id == "":
                raise ValueError(f"Track A target {target.slug!r} is missing pdb_id")
            target_seqs = fetch_target_chain_sequences(
                pdb_id=target.pdb_id,
                target_chains=target.target_chains,
                trim_range=target.trim_range,
            )

        msa_cache_root = (
            Path(self.config.cache_dir) / "target_msas"
            if self.config.cache_dir is not None and self.config.cache_dir != ""
            else Path.home() / ".boltz" / "target_msas"
        )
        cached_msa_map: dict[str, Path] = {}
        for seq in target_seqs.values():
            seq_hash = hashlib.sha256(seq.encode("utf-8")).hexdigest()[:24]
            candidate_a3m = msa_cache_root / f"{seq_hash}.a3m"
            if candidate_a3m.is_file():
                cached_msa_map[seq_hash] = candidate_a3m

        yaml_text, target_len, binder_len = build_boltz2_yaml(
            target_chain_seqs=target_seqs,
            candidate_sequence=payload.sequence,
            track=target.track,
            cached_msa_paths=cached_msa_map,
        )

        if target.track != "enzyme_redesign" and target_len > self.config.max_target_residues:
            raise ValueError(
                f"Target {target.slug!r} untrimmed receptor length ({target_len} aa) exceeds "
                f"safe GPU memory ceiling ({self.config.max_target_residues} aa). "
                "Add reference_metadata.trim_range around the binding domain."
            )

        with tempfile.TemporaryDirectory(prefix=f"uc_boltz2_{target.slug}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            yaml_path = tmp_dir / "complex.yaml"
            out_dir = tmp_dir / "out"
            yaml_path.write_text(yaml_text, encoding="utf-8")

            cmd = [
                *cmd_prefix,
                "predict",
                str(yaml_path),
                "--out_dir",
                str(out_dir),
                "--model",
                "boltz2",
                "--recycling_steps",
                str(self.config.recycling_steps),
                "--sampling_steps",
                str(self.config.sampling_steps),
                "--diffusion_samples",
                str(self.config.diffusion_samples),
                "--accelerator",
                self.config.accelerator,
                "--output_format",
                "mmcif",
                "--write_full_pae",
            ]
            if sys.platform == "win32":
                cmd.extend(["--num_workers", "0", "--no_kernels"])
            if self.config.use_msa_server:
                cmd.append("--use_msa_server")
            if self.config.cache_dir is not None and self.config.cache_dir != "":
                cmd.extend(["--cache", self.config.cache_dir])

            env = os.environ.copy()
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                stderr_tail = (proc.stderr or proc.stdout or "")[-1200:]
                raise RuntimeError(
                    f"Boltz-2 exited with code {proc.returncode}: {stderr_tail}"
                )

            ipsae, iptm, plddt, ptm, cif_path = _extract_confidence_metrics(
                pred_dir=out_dir,
                target_len=target_len,
                binder_len=binder_len,
                track=target.track,
            )
            cif_content = cif_path.read_text(encoding="utf-8", errors="replace")
            artifact_sha256 = hashlib.sha256(cif_content.encode("utf-8")).hexdigest()

            # Persist generated target .a3m MSAs to reusable cache to skip ColabFold HTTP calls
            if target_seqs:
                generated_a3ms = sorted(out_dir.rglob("*.a3m"))
                if len(generated_a3ms) == 1 and len(target_seqs) == 1:
                    only_seq = next(iter(target_seqs.values()))
                    seq_hash = hashlib.sha256(only_seq.encode("utf-8")).hexdigest()[:24]
                    dest_a3m = msa_cache_root / f"{seq_hash}.a3m"
                    if not dest_a3m.is_file():
                        msa_cache_root.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(generated_a3ms[0], dest_a3m)

        gravy = compute_gravy(payload.sequence)
        solubility = compute_solubility_index(payload.sequence)
        if self._cached_weights_sha256 is None:
            self._cached_weights_sha256 = _compute_checkpoint_sha256(self.config.cache_dir)

        failure_tags: list[str] = []
        if target.track == "enzyme_redesign":
            composite = round(0.50 * ptm + 0.30 * plddt + 0.20 * solubility, 4)
            if ptm < 0.70:
                failure_tags.append("low_fold_ptm")
        else:
            assert ipsae is not None and iptm is not None
            composite = round(
                0.45 * ipsae + 0.20 * iptm + 0.20 * plddt + 0.15 * solubility,
                4,
            )
            if target.min_ipsae_threshold is not None and ipsae < target.min_ipsae_threshold:
                failure_tags.append("low_ipsae")
            if ptm < 0.50:
                failure_tags.append("unfolded_backbone")

        if plddt < target.min_plddt_threshold:
            failure_tags.append("low_plddt")
        if solubility < 0.50:
            failure_tags.append("poor_solubility")

        passed = len(failure_tags) == 0
        if passed:
            summary = None
        elif target.track == "enzyme_redesign":
            summary = (
                f"Boltz-2 Tier 1 GPU physics rejected enzyme variant "
                f"(pTM={ptm:.3f}, pLDDT={plddt:.3f}, sol={solubility:.3f}): "
                f"{', '.join(failure_tags)}"
            )
        else:
            summary = (
                f"Boltz-2 Tier 1 GPU physics rejected candidate "
                f"(ipSAE={ipsae:.3f}, ipTM={iptm:.3f}, pLDDT={plddt:.3f}, sol={solubility:.3f}): "
                f"{', '.join(failure_tags)}"
            )

        return VerificationOutcome(
            status="verified" if passed else "graveyard",
            metrics=VerificationMetrics(
                ipsae=ipsae,
                iptm=iptm,
                plddt=plddt,
                ptm=ptm,
                solubility=solubility,
                gravy=gravy,
                model_reference=self.config.verifier_version,
                calibration_status="single_model_structure_prediction",
            ),
            composite_score=composite,
            failure_tags=tuple(failure_tags),
            failure_summary=summary,
            structure_cif_content=cif_content,
            artifact_sha256=artifact_sha256,
            model_weights_sha256=self._cached_weights_sha256,
        )
