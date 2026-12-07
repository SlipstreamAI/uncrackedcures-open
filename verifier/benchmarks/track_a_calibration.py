"""Track A Multi-Oracle & Wet-Lab Calibration Benchmark Harness (Apache-2.0).

Zero-dependency scientific benchmark evaluator for UncrackedCures Track A
(`binder_design` and `enzyme_redesign`), emitting an auditable CC BY-SA 4.0
JSON report covering:
  - Tier 1A (Boltz-2 Dunbrack ipSAE) vs. Tier 1B (OpenMM Amber14 / Chai-1)
    cross-oracle consensus & single-model reward-hacking rate
  - Tier 1 computational score vs. Tier 2 physical wet-lab ground truth
    (exact Mann-Whitney U AUROC, Spearman rho vs. -log10(Kd) / activity,
    Precision@K, and hit rate)
  - Optional Graveyard-to-Breakthrough lineage rescue deltas

Usage:
    uv run python benchmarks/track_a_calibration.py --input track_a_eval.jsonl

License: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.cellgemma_calibration import (
    compute_auroc,
    compute_precision_at_k,
    compute_spearman_rho,
)


@dataclass(frozen=True, slots=True)
class TrackACalibrationSample:
    """Single Track A candidate with Tier 1A, optional Tier 1B, and optional Tier 2 data."""

    submission_id: str
    target_slug: str
    boltz2_ipsae: float
    boltz2_passed: bool
    openmm_passed: bool | None = None
    chai1_iptm: float | None = None
    wetlab_hit: bool | None = None
    wetlab_kd_nm: float | None = None
    wetlab_activity: float | None = None
    parent_score: float | None = None


@dataclass(frozen=True, slots=True)
class TrackACalibrationReport:
    """Auditable Track A cross-oracle and wet-lab calibration scorecard."""

    sample_count: int
    targets_covered: int
    openmm_checked_count: int
    openmm_agreement_rate: float | None
    reward_hack_flag_count: int
    chai1_paired_count: int
    chai1_spearman_rho: float | None
    wetlab_evaluated_count: int
    wetlab_hit_count: int
    wetlab_hit_rate: float | None
    wetlab_auroc: float | None
    wetlab_spearman_rho: float | None
    wetlab_precision_at_k: float | None
    k: int
    rescue_pair_count: int
    avg_rescue_delta: float | None


def evaluate_track_a_calibration(
    samples: list[TrackACalibrationSample],
    k: int = 10,
) -> TrackACalibrationReport:
    """Evaluate cross-oracle agreement and Tier 1 -> Tier 2 wet-lab calibration."""
    if not samples:
        raise ValueError("samples must be non-empty")

    targets = {s.target_slug for s in samples}

    openmm_checked = [s for s in samples if s.openmm_passed is not None]
    openmm_agreed = sum(1 for s in openmm_checked if s.boltz2_passed == s.openmm_passed)
    reward_hack_flags = sum(
        1 for s in openmm_checked if s.boltz2_passed and s.openmm_passed is False
    )
    openmm_rate = (
        round(openmm_agreed / len(openmm_checked), 4) if openmm_checked else None
    )

    chai_pairs = [s for s in samples if s.chai1_iptm is not None]
    chai_rho: float | None = None
    if len(chai_pairs) >= 3:
        chai_rho = compute_spearman_rho(
            [s.boltz2_ipsae for s in chai_pairs],
            [float(s.chai1_iptm) for s in chai_pairs if s.chai1_iptm is not None],
        )

    wetlab_samples = [s for s in samples if s.wetlab_hit is not None]
    wetlab_hits = sum(1 for s in wetlab_samples if s.wetlab_hit is True)
    wetlab_hit_rate = (
        round(wetlab_hits / len(wetlab_samples), 4) if wetlab_samples else None
    )

    wetlab_auroc: float | None = None
    wetlab_p_at_k: float | None = None
    eff_k = min(k, len(wetlab_samples)) if wetlab_samples else k
    if len(wetlab_samples) >= 2:
        labels = [bool(s.wetlab_hit) for s in wetlab_samples]
        scores = [s.boltz2_ipsae for s in wetlab_samples]
        if any(labels) and not all(labels):
            wetlab_auroc = compute_auroc(labels, scores)
        wetlab_p_at_k = compute_precision_at_k(labels, scores, max(1, eff_k))

    # Quantitatively correlate Boltz-2 ipSAE against experimental binding (-log10 Kd) or activity
    quant_preds: list[float] = []
    quant_truth: list[float] = []
    for s in wetlab_samples:
        if s.wetlab_kd_nm is not None and s.wetlab_kd_nm > 0:
            quant_preds.append(s.boltz2_ipsae)
            quant_truth.append(-math.log10(s.wetlab_kd_nm))
        elif s.wetlab_activity is not None:
            quant_preds.append(s.boltz2_ipsae)
            quant_truth.append(s.wetlab_activity)

    wetlab_rho = (
        compute_spearman_rho(quant_truth, quant_preds) if len(quant_preds) >= 3 else None
    )

    rescue_deltas = [
        s.boltz2_ipsae - s.parent_score
        for s in samples
        if s.parent_score is not None and s.boltz2_passed
    ]
    avg_rescue = (
        round(sum(rescue_deltas) / len(rescue_deltas), 4) if rescue_deltas else None
    )

    return TrackACalibrationReport(
        sample_count=len(samples),
        targets_covered=len(targets),
        openmm_checked_count=len(openmm_checked),
        openmm_agreement_rate=openmm_rate,
        reward_hack_flag_count=reward_hack_flags,
        chai1_paired_count=len(chai_pairs),
        chai1_spearman_rho=chai_rho,
        wetlab_evaluated_count=len(wetlab_samples),
        wetlab_hit_count=wetlab_hits,
        wetlab_hit_rate=wetlab_hit_rate,
        wetlab_auroc=wetlab_auroc,
        wetlab_spearman_rho=wetlab_rho,
        wetlab_precision_at_k=wetlab_p_at_k,
        k=eff_k,
        rescue_pair_count=len(rescue_deltas),
        avg_rescue_delta=avg_rescue,
    )


def load_track_a_samples_jsonl(path: Path) -> list[TrackACalibrationSample]:
    """Load Track A benchmark samples from a JSONL file."""
    records: list[TrackACalibrationSample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean:
            continue
        raw: dict[str, Any] = json.loads(clean)
        records.append(
            TrackACalibrationSample(
                submission_id=str(raw["submission_id"]),
                target_slug=str(raw.get("target_slug", "unknown")),
                boltz2_ipsae=float(raw["boltz2_ipsae"]),
                boltz2_passed=bool(raw["boltz2_passed"]),
                openmm_passed=(
                    None if raw.get("openmm_passed") is None else bool(raw["openmm_passed"])
                ),
                chai1_iptm=(
                    None if raw.get("chai1_iptm") is None else float(raw["chai1_iptm"])
                ),
                wetlab_hit=(
                    None if raw.get("wetlab_hit") is None else bool(raw["wetlab_hit"])
                ),
                wetlab_kd_nm=(
                    None if raw.get("wetlab_kd_nm") is None else float(raw["wetlab_kd_nm"])
                ),
                wetlab_activity=(
                    None if raw.get("wetlab_activity") is None else float(raw["wetlab_activity"])
                ),
                parent_score=(
                    None if raw.get("parent_score") is None else float(raw["parent_score"])
                ),
            )
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Track A cross-oracle consensus and Tier 2 wet-lab calibration"
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to Track A eval JSONL")
    parser.add_argument("--k", type=int, default=10, help="Top-K for Precision@K")
    args = parser.parse_args()

    samples = load_track_a_samples_jsonl(args.input)
    report = evaluate_track_a_calibration(samples, k=args.k)
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
