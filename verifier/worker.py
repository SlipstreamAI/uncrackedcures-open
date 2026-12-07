"""UncrackedCures Tier 1 GPU Physics Verifier Core (Sprint 2 — Zero Stubs).

Provides strictly typed contracts and routing for:
- Track A (`binder_design`, `enzyme_redesign`): Real Boltz-2 (MIT) folding + Dunbrack ipSAE
- Track B (`cell_perturbation`): Real `google/cellgemma-e4b` (Apache 2.0) virtual-cell screening
- Cross-language canonical SHA-256 commit-reveal parity with the Next.js & Supabase gateway

Run checks with Astral tooling:
    uv run ty check
    uv run ruff check .
    uv run python -m unittest discover -s tests

License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Literal, Protocol

from boltz2_backend import Boltz2Config, Boltz2VerifierBackend, build_boltz2_yaml
from cellgemma_backend import CellGemmaConfig, CellGemmaVerifierBackend
from ipsae import compute_dunbrack_ipsae
from tier1c_developability import evaluate_tier1c_developability

TrackName = Literal["binder_design", "enzyme_redesign", "cell_perturbation"]
VerificationStatus = Literal["verified", "graveyard"]
Modality = Literal["small_molecule", "cytokine", "crispr_edit"]


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Unified scientific target specification mirroring `public.targets`."""

    id: str
    slug: str
    name: str
    track: TrackName
    pdb_id: str | None = None
    target_chains: str | None = None
    trim_range: str | None = None
    model_reference: str | None = None
    cell_line: str | None = None
    baseline_state: str | None = None
    desired_phenotype: str | None = None
    min_ipsae_threshold: float | None = None
    min_plddt_threshold: float = 0.80
    min_phenotype_shift: float | None = None
    min_viability_score: float | None = None
    max_dosage_um: float | None = None
    max_combination_size: int | None = None


@dataclass(frozen=True, slots=True)
class TrackAPayload:
    """Amino acid sequence candidate payload for Track A."""

    sequence: str


@dataclass(frozen=True, slots=True)
class PerturbationItem:
    """Single perturbation entry for Track B CellGemma screens."""

    modality: Modality
    identifier: str
    dosage_um: float | None = None


@dataclass(frozen=True, slots=True)
class TrackBPayload:
    """Cellular perturbation payload for Track B (`google/cellgemma-e4b`)."""

    perturbations: tuple[PerturbationItem, ...]


@dataclass(frozen=True, slots=True)
class VerificationMetrics:
    """Structured Tier 1 GPU physics metrics persisted to `submissions.metrics`."""

    ipsae: float | None = None
    iptm: float | None = None
    plddt: float | None = None
    ptm: float | None = None
    solubility: float | None = None
    gravy: float | None = None
    phenotype_shift_score: float | None = None
    viability_score: float | None = None
    confidence: float | None = None
    model_reference: str | None = None
    calibration_status: str | None = None
    openmm_energy_kcal_mol: float | None = None
    openmm_ca_rmsd: float | None = None
    openmm_clashes: int | None = None
    openmm_passed: bool | None = None
    chai1_iptm: float | None = None
    chai1_plddt: float | None = None
    tier1b_engine: str | None = None
    tier1c_developability: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.ipsae is not None:
            result["ipsae"] = self.ipsae
        if self.iptm is not None:
            result["iptm"] = self.iptm
        if self.plddt is not None:
            result["plddt"] = self.plddt
        if self.ptm is not None:
            result["ptm"] = self.ptm
        if self.solubility is not None:
            result["solubility"] = self.solubility
        if self.gravy is not None:
            result["gravy"] = self.gravy
        if self.phenotype_shift_score is not None:
            result["phenotype_shift_score"] = self.phenotype_shift_score
        if self.viability_score is not None:
            result["viability_score"] = self.viability_score
        if self.confidence is not None:
            result["confidence"] = self.confidence
        if self.model_reference is not None:
            result["model_reference"] = self.model_reference
        if self.calibration_status is not None:
            result["calibration_status"] = self.calibration_status
        if self.openmm_energy_kcal_mol is not None:
            result["openmm_energy_kcal_mol"] = self.openmm_energy_kcal_mol
        if self.openmm_ca_rmsd is not None:
            result["openmm_ca_rmsd"] = self.openmm_ca_rmsd
        if self.openmm_clashes is not None:
            result["openmm_clashes"] = self.openmm_clashes
        if self.openmm_passed is not None:
            result["openmm_passed"] = self.openmm_passed
        if self.chai1_iptm is not None:
            result["chai1_iptm"] = self.chai1_iptm
        if self.chai1_plddt is not None:
            result["chai1_plddt"] = self.chai1_plddt
        if self.tier1b_engine is not None:
            result["tier1b_engine"] = self.tier1b_engine
        if self.tier1c_developability is not None:
            result["tier1c_developability"] = self.tier1c_developability
        return result


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    """Result returned by a real Tier 1 GPU verifier backend."""

    status: VerificationStatus
    metrics: VerificationMetrics
    composite_score: float
    failure_tags: tuple[str, ...] = field(default_factory=tuple)
    failure_summary: str | None = None
    structure_cif_content: str | None = None
    artifact_sha256: str | None = None
    model_weights_sha256: str | None = None


class TrackAVerifierBackend(Protocol):
    """Protocol implemented by Boltz-2 / Chai-1 GPU physics backends."""

    def score_sequence(
        self,
        target: TargetSpec,
        payload: TrackAPayload,
    ) -> VerificationOutcome: ...


class TrackBVerifierBackend(Protocol):
    """Protocol implemented by `google/cellgemma-e4b` GPU backends."""

    def score_perturbation(
        self,
        target: TargetSpec,
        payload: TrackBPayload,
    ) -> VerificationOutcome: ...


def canonical_stringify(payload: object) -> str:
    """Serialize JSON canonically to match TypeScript `canonicalStringify` byte-for-byte."""
    if isinstance(payload, float):
        if not math.isfinite(payload):
            raise ValueError("Non-finite JSON number")
        if payload == 0:
            return "0"
        magnitude = abs(payload)
        if 1e-6 <= magnitude < 1e21:
            value = format(Decimal(repr(payload)), "f")
            return value.rstrip("0").rstrip(".") if "." in value else value
        mantissa, exponent = repr(payload).lower().split("e")
        mantissa = mantissa.removesuffix(".0")
        power = int(exponent)
        return f"{mantissa}e{'+' if power >= 0 else ''}{power}"
    if isinstance(payload, list):
        return "[" + ",".join(canonical_stringify(item) for item in payload) + "]"
    if isinstance(payload, dict):
        keys = sorted(payload, key=lambda key: str(key).encode("utf-16be"))
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + canonical_stringify(payload[key])
            for key in keys
        ) + "}"
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def compute_commit_hash(payload: object, salt: str, contributor_id: str) -> str:
    """Compute SHA-256 commit digest matching `/api/v1/submissions/reveal`."""
    canonical = canonical_stringify(payload)
    preimage = f"{canonical}:{salt}:{contributor_id}".encode()
    return hashlib.sha256(preimage).hexdigest()


class DigitalTwinRouter:
    """Routes Tier 0 screened candidates to real Track A (Boltz-2) or Track B (CellGemma) GPUs."""

    def __init__(
        self,
        track_a_backend: TrackAVerifierBackend,
        track_b_backend: TrackBVerifierBackend,
    ) -> None:
        self._track_a = track_a_backend
        self._track_b = track_b_backend

    def verify(
        self,
        target: TargetSpec,
        payload: TrackAPayload | TrackBPayload,
    ) -> VerificationOutcome:
        if target.track == "cell_perturbation":
            if not isinstance(payload, TrackBPayload):
                raise TypeError("cell_perturbation target requires TrackBPayload")
            return self._track_b.score_perturbation(target, payload)

        if not isinstance(payload, TrackAPayload):
            raise TypeError(f"{target.track} target requires TrackAPayload")
        outcome = self._track_a.score_sequence(target, payload)
        if outcome.status == "verified" and outcome.metrics.tier1c_developability is None:
            dev_metrics = evaluate_tier1c_developability(payload.sequence)
            return replace(
                outcome,
                metrics=replace(outcome.metrics, tier1c_developability=dev_metrics),
            )
        return outcome


def build_default_router(
    boltz_config: Boltz2Config | None = None,
    cellgemma_config: CellGemmaConfig | None = None,
) -> DigitalTwinRouter:
    """Construct the real Sprint 2 Tier 1 GPU physics router (zero stubs)."""
    return DigitalTwinRouter(
        track_a_backend=Boltz2VerifierBackend(config=boltz_config),
        track_b_backend=CellGemmaVerifierBackend(config=cellgemma_config),
    )


def run_self_check() -> dict[str, object]:
    """Deterministic CPU-safe self-check of commit-reveal, Dunbrack ipSAE & YAML generation."""
    digest = compute_commit_hash(
        {"sequence": "MKLAVILG"},
        "unit-test-salt",
        "00000000-0000-4000-8000-000000000001",
    )
    pae = [[1.5 for _ in range(10)] for _ in range(10)]
    ipsae_val = compute_dunbrack_ipsae(pae, chain_a_len=6, chain_b_len=4)
    yaml_text, t_len, b_len = build_boltz2_yaml({"A": "MKLAVILG"}, "DKEARQVL", "binder_design")
    tier1c = evaluate_tier1c_developability(
        "SEQLKDAIRTVEHQALKEAFQSPDTKLREAVQYIHGEALQKDTRVSEFLKQA"
    )

    boltz_backend = Boltz2VerifierBackend()
    cellgemma_backend = CellGemmaVerifierBackend()
    return {
        "self_test": "ok",
        "commit_hash_len": len(digest),
        "sample_dunbrack_ipsae": ipsae_val,
        "yaml_ok": t_len == 8 and b_len == 8 and "version: 1" in yaml_text,
        "tier1c_developability_ok": bool(tier1c["developability_pass"]),
        "boltz2_installed": boltz_backend.is_available(),
        "cellgemma_installed": cellgemma_backend.is_available(),
    }


if __name__ == "__main__":
    print(json.dumps(run_self_check(), indent=2))
