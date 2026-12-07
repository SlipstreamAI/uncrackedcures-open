"""Tier 1C In-Silico Developability & Immunogenicity Gate (pure Python, Apache-2.0).

Deterministic sequence-level biophysical triage executed on Track A Tier 1
candidates BEFORE wet-lab synthesis to flag preclinical lead-optimization risks:

- Sliding-window (7-aa) Kyte-Doolittle hydrophobic aggregation patches
- Henderson-Hasselbalch net charge at pH 7.4, estimated isoelectric point (pI),
  and physiological solubility / polyreactivity / viscosity risk flags
- Chemical degradation liabilities:
  - Asparagine deamidation (`NG`, `NS`, `NT`)
  - Aspartate isomerization (`DG`, `DS`)
  - Oxidation-prone `M` / `W` density
  - Unpaired cysteine count (free thiol covalent aggregation risk)
  - Dibasic protease cleavage motifs (`RR`, `KR`, `KK`)
- Sequence complexity & human-like biophysical immunogenicity triage:
  - Shannon sequence entropy and homopolymer repeat runs
  - Extreme aromatic/hydrophobic 9-mer clusters reminiscent of MHC-II P1/P9
    hydrophobic anchor density

Scientific honesty notice:
All outputs are deterministic in-silico developability and immunogenicity triage
heuristics, NOT clinical, toxicological, or wet-lab proof.

License: Apache-2.0
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from ipsae import KYTE_DOOLITTLE, compute_gravy

CANONICAL_AMINO_ACIDS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

HYDROPHOBIC_WINDOW_SIZE: int = 7
STICKY_PATCH_KD_THRESHOLD: float = 1.6
HIGH_PEAK_KD_THRESHOLD: float = 2.2
SEVERE_PEAK_KD_THRESHOLD: float = 2.8

# Standard textbook/Lehninger ionizable group pKa constants
PKA_N_TERM: float = 8.0
PKA_C_TERM: float = 3.1
PKA_POSITIVE: dict[str, float] = {"K": 10.5, "R": 12.5, "H": 6.0}
PKA_NEGATIVE: dict[str, float] = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1}

DEAMIDATION_MOTIFS: tuple[str, ...] = ("NG", "NS", "NT")
ISOMERIZATION_MOTIFS: tuple[str, ...] = ("DG", "DS")
DIBASIC_MOTIFS: frozenset[str] = frozenset({"RR", "KR", "KK"})

# MHC-II binding groove P1/P9 hydrophobic & aromatic anchor heuristic sets
MHC2_P1_ANCHORS: frozenset[str] = frozenset("FWYILVM")
MHC2_P9_ANCHORS: frozenset[str] = frozenset("ILVMFWYA")
HYDROPHOBIC_AROMATIC_SET: frozenset[str] = frozenset("FWYILVM")
AROMATIC_SET: frozenset[str] = frozenset("FWY")

MIN_DEVELOPABILITY_SCORE: float = 0.60

TIER1C_DISCLAIMER: str = (
    "In-silico developability and immunogenicity triage heuristics only "
    "(deterministic sequence-level biophysical estimates, not clinical, "
    "toxicological, or wet-lab proof)."
)


def compute_hydrophobic_patches(
    sequence: str,
    window_size: int = HYDROPHOBIC_WINDOW_SIZE,
    threshold: float = STICKY_PATCH_KD_THRESHOLD,
) -> tuple[float, int, int]:
    """Compute sliding-window Kyte-Doolittle peak and sticky hydrophobic patch counts.

    Overlapping windows exceeding `threshold` are merged into distinct contiguous
    hydrophobic patch regions.

    Returns:
        `(hydrophobic_window_peak, sticky_hydrophobic_patch_count, sticky_hydrophobic_window_count)`
    """
    if not sequence:
        return 0.0, 0, 0

    eff_window = min(max(1, window_size), len(sequence))
    kd_values = [KYTE_DOOLITTLE.get(aa, 0.0) for aa in sequence]

    window_sum = sum(kd_values[:eff_window])
    window_means: list[float] = [window_sum / eff_window]
    for idx in range(eff_window, len(kd_values)):
        window_sum += kd_values[idx] - kd_values[idx - eff_window]
        window_means.append(window_sum / eff_window)

    peak = round(max(window_means), 4)
    sticky_starts = [idx for idx, mean in enumerate(window_means) if mean >= threshold]
    sticky_window_count = len(sticky_starts)

    # Merge overlapping sticky windows [start, start + eff_window - 1] into distinct patches
    patch_count = 0
    current_patch_end = -1
    for start in sticky_starts:
        window_end = start + eff_window - 1
        if start > current_patch_end:
            patch_count += 1
            current_patch_end = window_end
        elif window_end > current_patch_end:
            current_patch_end = window_end

    return peak, patch_count, sticky_window_count


def compute_net_charge(sequence: str, ph: float = 7.4) -> float:
    """Estimate net polypeptide charge at a given pH via Henderson-Hasselbalch."""
    if not sequence:
        return 0.0

    counts = Counter(sequence)
    positive = 1.0 / (1.0 + math.pow(10.0, ph - PKA_N_TERM))
    for aa, pka in PKA_POSITIVE.items():
        if counts[aa]:
            positive += counts[aa] / (1.0 + math.pow(10.0, ph - pka))

    negative = 1.0 / (1.0 + math.pow(10.0, PKA_C_TERM - ph))
    for aa, pka in PKA_NEGATIVE.items():
        if counts[aa]:
            negative += counts[aa] / (1.0 + math.pow(10.0, pka - ph))

    return float(positive - negative)


def estimate_isoelectric_point(sequence: str) -> float:
    """Estimate isoelectric point (pI) in [0.0, 14.0] via deterministic bisection."""
    if not sequence:
        return 0.0

    low = 0.0
    high = 14.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        if compute_net_charge(sequence, mid) > 0.0:
            low = mid
        else:
            high = mid
    return round(0.5 * (low + high), 2)


def compute_sequence_entropy(sequence: str) -> float:
    """Compute Shannon amino-acid composition entropy in bits (max ~4.322)."""
    if not sequence:
        return 0.0
    total = len(sequence)
    counts = Counter(sequence)
    entropy = -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())
    return round(entropy, 4)


def compute_max_homopolymer_run(sequence: str) -> int:
    """Return the maximum consecutive identical amino-acid run length."""
    if not sequence:
        return 0
    best = 1
    current = 1
    for idx in range(1, len(sequence)):
        if sequence[idx] == sequence[idx - 1]:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


def compute_mhc2_anchor_clusters(sequence: str) -> tuple[int, float]:
    """Count 9-mer windows resembling dense MHC-II P1/P9 hydrophobic/aromatic anchor clusters.

    Flags 9-mers with bulky hydrophobic/aromatic P1 (`F/W/Y/I/L/V/M`), hydrophobic
    P9 (`I/L/V/M/F/W/Y/A`), internal P4 or P6 hydrophobic support, and >= 5 total
    aromatic/hydrophobic anchor residues within the 9-mer.

    Returns:
        `(mhc2_anchor_cluster_count, mhc2_anchor_cluster_density)`
    """
    if len(sequence) < 9:
        return 0, 0.0

    total_windows = len(sequence) - 8
    clusters = 0
    for idx in range(total_windows):
        window = sequence[idx : idx + 9]
        if window[0] not in MHC2_P1_ANCHORS or window[8] not in MHC2_P9_ANCHORS:
            continue
        if window[3] not in MHC2_P9_ANCHORS and window[5] not in MHC2_P9_ANCHORS:
            continue
        anchor_rich = sum(1 for aa in window if aa in HYDROPHOBIC_AROMATIC_SET)
        if anchor_rich >= 5:
            clusters += 1

    return clusters, round(clusters / total_windows, 4)


def _count_overlapping_dimers(sequence: str, targets: frozenset[str] | tuple[str, ...]) -> int:
    if len(sequence) < 2:
        return 0
    target_set = targets if isinstance(targets, frozenset) else frozenset(targets)
    return sum(1 for idx in range(len(sequence) - 1) if sequence[idx : idx + 2] in target_set)


def evaluate_tier1c_developability(sequence: str) -> dict[str, Any]:
    """Run deterministic Tier 1C in-silico developability & immunogenicity triage.

    Args:
        sequence: Candidate Track A amino-acid sequence.

    Returns:
        JSON-serializable dict with biophysical risk metrics, `developability_score`
        in `[0.0, 1.0]`, `developability_pass` bool, structured `developability_flags`,
        and `tier1c_disclaimer`.
    """
    normalized = "".join(sequence.split()).upper()
    clean_seq = "".join(ch for ch in normalized if ch in CANONICAL_AMINO_ACIDS)
    non_canonical_count = len(normalized) - len(clean_seq)

    if not clean_seq:
        empty_flags: list[str] = ["empty_sequence"]
        if non_canonical_count > 0:
            empty_flags.append("non_canonical_residues")
        return {
            "sequence_length": 0,
            "gravy": 0.0,
            "hydrophobic_window_peak": 0.0,
            "sticky_hydrophobic_patch_count": 0,
            "sticky_hydrophobic_window_count": 0,
            "net_charge_ph74": 0.0,
            "charge_density_ph74": 0.0,
            "estimated_pi": 0.0,
            "deamidation_motif_count": 0,
            "deamidation_motifs": {"NG": 0, "NS": 0, "NT": 0},
            "isomerization_motif_count": 0,
            "isomerization_motifs": {"DG": 0, "DS": 0},
            "oxidation_residue_count": 0,
            "oxidation_mw_density": 0.0,
            "cysteine_count": 0,
            "unpaired_cysteine_count": 0,
            "dibasic_cleavage_motif_count": 0,
            "sequence_entropy_bits": 0.0,
            "max_homopolymer_run": 0,
            "aromatic_density": 0.0,
            "mhc2_anchor_cluster_count": 0,
            "mhc2_anchor_cluster_density": 0.0,
            "non_canonical_count": non_canonical_count,
            "developability_score": 0.0,
            "developability_pass": False,
            "developability_flags": empty_flags,
            "tier1c_disclaimer": TIER1C_DISCLAIMER,
        }

    seq_len = len(clean_seq)
    counts = Counter(clean_seq)
    flags: list[str] = []

    # 1. Surface / sliding-window hydrophobic aggregation risk
    gravy = compute_gravy(clean_seq)
    window_peak, sticky_patch_count, sticky_window_count = compute_hydrophobic_patches(clean_seq)

    agg_penalty = 0.0
    if window_peak >= STICKY_PATCH_KD_THRESHOLD:
        agg_penalty += min(0.28, (window_peak - STICKY_PATCH_KD_THRESHOLD) * 0.18)
    if sticky_patch_count > 0:
        agg_penalty += min(
            0.22,
            sticky_patch_count * 0.07 + max(0, sticky_window_count - 2) * 0.02,
        )
    if gravy > 0.2:
        agg_penalty += min(0.15, (gravy - 0.2) * 0.20)
    agg_penalty = min(0.48, agg_penalty)

    if window_peak >= HIGH_PEAK_KD_THRESHOLD:
        flags.append("high_hydrophobic_patch_peak")
    if sticky_patch_count >= 2 or sticky_window_count >= 5:
        flags.append("multiple_sticky_hydrophobic_patches")
    if gravy >= 0.4:
        flags.append("high_overall_hydrophobicity")

    # 2. Net charge at pH 7.4, estimated pI, and solubility / viscosity risk
    net_charge_ph74 = round(compute_net_charge(clean_seq, ph=7.4), 3)
    charge_density_ph74 = round(net_charge_ph74 / seq_len, 4)
    estimated_pi = estimate_isoelectric_point(clean_seq)

    charge_penalty = 0.0
    if 6.8 <= estimated_pi <= 8.0 and abs(net_charge_ph74) < 1.0:
        flags.append("near_neutral_pi_solubility_risk")
        charge_penalty += 0.08
    if net_charge_ph74 > 12.0 or (seq_len >= 12 and charge_density_ph74 > 0.18):
        flags.append("high_positive_charge_polyreactivity_risk")
        charge_penalty += 0.14
    if net_charge_ph74 < -15.0 or (seq_len >= 12 and charge_density_ph74 < -0.22):
        flags.append("high_negative_charge_viscosity_risk")
        charge_penalty += 0.12
    charge_penalty = min(0.22, charge_penalty)

    # 3. Chemical degradation liability motifs
    ng_count = _count_overlapping_dimers(clean_seq, ("NG",))
    ns_count = _count_overlapping_dimers(clean_seq, ("NS",))
    nt_count = _count_overlapping_dimers(clean_seq, ("NT",))
    deamidation_count = ng_count + ns_count + nt_count

    dg_count = _count_overlapping_dimers(clean_seq, ("DG",))
    ds_count = _count_overlapping_dimers(clean_seq, ("DS",))
    isomerization_count = dg_count + ds_count

    oxidation_count = counts["M"] + counts["W"]
    oxidation_mw_density = round(oxidation_count / seq_len, 4)

    cysteine_count = counts["C"]
    unpaired_cysteine_count = cysteine_count % 2

    dibasic_count = _count_overlapping_dimers(clean_seq, DIBASIC_MOTIFS)

    chem_penalty = 0.0
    if deamidation_count > 0:
        flags.append("deamidation_liability")
        chem_penalty += min(0.18, ng_count * 0.08 + (ns_count + nt_count) * 0.04)
    if isomerization_count > 0:
        flags.append("aspartate_isomerization_liability")
        chem_penalty += min(0.14, dg_count * 0.07 + ds_count * 0.04)
    if oxidation_mw_density > 0.08:
        flags.append("high_oxidation_liability")
        chem_penalty += min(0.14, (oxidation_mw_density - 0.08) * 1.2)
    if unpaired_cysteine_count > 0:
        flags.append("unpaired_cysteine_liability")
        chem_penalty += 0.16
    if cysteine_count >= 6:
        flags.append("excess_cysteine_scrambling_risk")
        chem_penalty += 0.06
    if dibasic_count > 0:
        flags.append("dibasic_protease_cleavage_risk")
        chem_penalty += min(0.12, dibasic_count * 0.05)
    chem_penalty = min(0.45, chem_penalty)

    # 4. Sequence complexity & human-like biophysical immunogenicity triage
    entropy_bits = compute_sequence_entropy(clean_seq)
    max_homopolymer_run = compute_max_homopolymer_run(clean_seq)
    aromatic_density = round(sum(counts[aa] for aa in AROMATIC_SET) / seq_len, 4)
    mhc2_cluster_count, mhc2_cluster_density = compute_mhc2_anchor_clusters(clean_seq)

    immuno_complexity_penalty = 0.0
    if seq_len >= 12 and entropy_bits < 2.6:
        flags.append("low_sequence_complexity")
        immuno_complexity_penalty += 0.14
    if max_homopolymer_run >= 5:
        flags.append("homopolymer_repeat_risk")
        immuno_complexity_penalty += 0.12
    if mhc2_cluster_density > 0.20 or mhc2_cluster_count >= 5 or aromatic_density > 0.22:
        flags.append("elevated_mhc2_anchor_cluster_risk")
        immuno_complexity_penalty += min(
            0.18,
            max(mhc2_cluster_density * 0.45, max(0.0, aromatic_density - 0.18) * 1.2),
        )
    if non_canonical_count > 0:
        flags.append("non_canonical_residues")
        immuno_complexity_penalty += 0.25
    immuno_complexity_penalty = min(0.30, immuno_complexity_penalty)

    total_penalty = agg_penalty + charge_penalty + chem_penalty + immuno_complexity_penalty
    developability_score = round(max(0.0, min(1.0, 1.0 - total_penalty)), 4)

    severe_aggregation = window_peak >= SEVERE_PEAK_KD_THRESHOLD and sticky_window_count >= 4
    developability_pass = (
        developability_score >= MIN_DEVELOPABILITY_SCORE
        and non_canonical_count == 0
        and not severe_aggregation
    )

    return {
        "sequence_length": seq_len,
        "gravy": gravy,
        "hydrophobic_window_peak": window_peak,
        "sticky_hydrophobic_patch_count": sticky_patch_count,
        "sticky_hydrophobic_window_count": sticky_window_count,
        "net_charge_ph74": net_charge_ph74,
        "charge_density_ph74": charge_density_ph74,
        "estimated_pi": estimated_pi,
        "deamidation_motif_count": deamidation_count,
        "deamidation_motifs": {"NG": ng_count, "NS": ns_count, "NT": nt_count},
        "isomerization_motif_count": isomerization_count,
        "isomerization_motifs": {"DG": dg_count, "DS": ds_count},
        "oxidation_residue_count": oxidation_count,
        "oxidation_mw_density": oxidation_mw_density,
        "cysteine_count": cysteine_count,
        "unpaired_cysteine_count": unpaired_cysteine_count,
        "dibasic_cleavage_motif_count": dibasic_count,
        "sequence_entropy_bits": entropy_bits,
        "max_homopolymer_run": max_homopolymer_run,
        "aromatic_density": aromatic_density,
        "mhc2_anchor_cluster_count": mhc2_cluster_count,
        "mhc2_anchor_cluster_density": mhc2_cluster_density,
        "non_canonical_count": non_canonical_count,
        "developability_score": developability_score,
        "developability_pass": developability_pass,
        "developability_flags": flags,
        "tier1c_disclaimer": TIER1C_DISCLAIMER,
    }
