"""Held-out Perturb-seq / LINCS L1000 Calibration Benchmark Harness for Track B (#16).

Evaluates Track B model predictions (CellGemma / BioJEPA / scGPT) against held-out
experimental perturbation outcomes without external dependencies, emitting an auditable
CC BY-SA 4.0 calibration report covering:
  - AUROC (exact Mann-Whitney U rank statistic with tie handling)
  - Spearman rank correlation (rho) against measured LFC pathway shift
  - Precision@K for top-ranked candidate prioritization
  - Brier calibration error for predicted hit probabilities
  - Explicit promotion gate deciding whether a model may graduate beyond
    `two_stage_gene_residual_uncalibrated`

Usage:
    python benchmarks/cellgemma_calibration.py --input heldout_perturbseq.jsonl

License: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    """Single held-out experimental perturbation record paired with model predictions."""

    perturbation_id: str
    dataset: str
    ground_truth_hit: bool
    ground_truth_shift: float
    predicted_score: float
    predicted_prob: float


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Quantitative calibration report determining Track B promotion readiness."""

    dataset_summary: str
    sample_count: int
    positive_count: int
    auroc: float
    spearman_rho: float
    precision_at_k: float
    k: int
    brier_score: float
    promotion_gate_passed: bool
    gate_reasons: tuple[str, ...]


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            ranks[order[pos]] = avg_rank
        i = j + 1
    return ranks


def compute_auroc(labels: list[bool], scores: list[float]) -> float:
    """Compute exact AUROC using average-rank Mann-Whitney U statistic."""
    if len(labels) != len(scores) or len(labels) < 2:
        raise ValueError("labels and scores must have equal length >= 2")
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative sample")

    ranks = _average_ranks(scores)
    pos_rank_sum = sum(r for y, r in zip(labels, ranks, strict=True) if y)
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1) / 2.0)
    return round(u_stat / (n_pos * n_neg), 4)


def compute_spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman rank correlation with exact average-rank tie handling."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("xs and ys must have equal length >= 2")
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry, strict=True))
    den_x = math.sqrt(sum((a - mean_x) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - mean_y) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def compute_precision_at_k(labels: list[bool], scores: list[float], k: int) -> float:
    """Compute Precision@K over the top-K highest-scoring perturbations."""
    if k <= 0:
        raise ValueError("k must be positive")
    top_k = min(k, len(labels))
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    hits = sum(1 for idx in ranked_indices if labels[idx])
    return round(hits / top_k, 4)


def compute_brier_score(labels: list[bool], probs: list[float]) -> float:
    """Compute Brier score (mean squared probability error; lower is better)."""
    if len(labels) != len(probs) or not labels:
        raise ValueError("labels and probs must be non-empty and equal length")
    total = sum(((1.0 if y else 0.0) - p) ** 2 for y, p in zip(labels, probs, strict=True))
    return round(total / len(labels), 4)


def evaluate_calibration(
    samples: list[CalibrationSample],
    k: int = 10,
    min_auroc: float = 0.70,
    min_spearman: float = 0.35,
    max_brier: float = 0.22,
) -> CalibrationReport:
    """Run full calibration suite and evaluate whether Track B passes promotion thresholds."""
    labels = [s.ground_truth_hit for s in samples]
    gt_shifts = [s.ground_truth_shift for s in samples]
    scores = [s.predicted_score for s in samples]
    probs = [s.predicted_prob for s in samples]

    auroc = compute_auroc(labels, scores)
    spearman = compute_spearman_rho(gt_shifts, scores)
    eff_k = min(k, len(samples))
    p_at_k = compute_precision_at_k(labels, scores, eff_k)
    brier = compute_brier_score(labels, probs)

    reasons: list[str] = []
    if auroc < min_auroc:
        reasons.append(f"auroc {auroc:.4f} < {min_auroc:.2f}")
    if spearman < min_spearman:
        reasons.append(f"spearman_rho {spearman:.4f} < {min_spearman:.2f}")
    if brier > max_brier:
        reasons.append(f"brier_score {brier:.4f} > {max_brier:.2f}")

    datasets = sorted({s.dataset for s in samples})
    return CalibrationReport(
        dataset_summary=",".join(datasets),
        sample_count=len(samples),
        positive_count=sum(1 for y in labels if y),
        auroc=auroc,
        spearman_rho=spearman,
        precision_at_k=p_at_k,
        k=eff_k,
        brier_score=brier,
        promotion_gate_passed=len(reasons) == 0,
        gate_reasons=tuple(reasons),
    )


def load_samples_jsonl(path: Path) -> list[CalibrationSample]:
    """Load held-out calibration samples from a JSONL file."""
    records: list[CalibrationSample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean:
            continue
        raw: dict[str, Any] = json.loads(clean)
        records.append(
            CalibrationSample(
                perturbation_id=str(raw["perturbation_id"]),
                dataset=str(raw.get("dataset", "perturbseq")),
                ground_truth_hit=bool(raw["ground_truth_hit"]),
                ground_truth_shift=float(raw["ground_truth_shift"]),
                predicted_score=float(raw["predicted_score"]),
                predicted_prob=float(raw["predicted_prob"]),
            )
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Track B calibration against held-out Perturb-seq / LINCS L1000 data"
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to held-out JSONL file")
    parser.add_argument("--k", type=int, default=10, help="Top-K for Precision@K")
    args = parser.parse_args()

    samples = load_samples_jsonl(args.input)
    report = evaluate_calibration(samples, k=args.k)
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.promotion_gate_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
