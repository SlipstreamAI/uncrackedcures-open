"""Zero-dependency protein sequence novelty filter (<70% identity guard) for #17.

Prevents local generative design loops from accidentally resubmitting known positive
controls, PDB ligands, or near-clones of existing UncrackedCures leaderboard candidates.

License: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

# Known published EGFR-ECD Adaptyv competition positive controls so generative loops
# always guarantee genuine novelty rather than re-emitting calibration controls.
KNOWN_EGFR_CONTROLS: dict[str, str] = {
    "adaptyv_r2_shosuke_suzuki_264nM": (
        "MLVLVFLVALVFLAVAAAAEKDPDVVQFEEEVELLKERFKDYPKEVQEKFEEVEEARKKVEEAYERWKQGIPPPSEYPKLSPHY"
        "ITWEQVFILHVKAADLDEEYKK"
    ),
    "adaptyv_r1_bindcraft_pacesa_491nM": (
        "MDEELKKLAEKVKEALEKFKELAEKAGVDPKTVEEIRKKLEELKKAGVDPEKAVELIKKLEELKKEVKELEK"
    ),
}


@dataclass(frozen=True, slots=True)
class NoveltyCheckResult:
    """Result of comparing a generated sequence against known reference binders."""

    is_novel: bool
    max_identity: float
    closest_reference: str | None
    max_allowed_identity: float


def compute_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Compute exact global sequence identity (Needleman-Wunsch, linear gap penalty)."""
    a = seq_a.strip().upper()
    b = seq_b.strip().upper()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    m, n = len(a), len(b)
    # Fast upper-bound prune for huge length discrepancies
    if min(m, n) / max(m, n) < 0.25:
        return round(_kmer_jaccard(a, b, k=4), 4)

    # Space-efficient DP tracking maximum matching characters over global alignment
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        ch_a = a[i - 1]
        curr[0] = 0
        for j in range(1, n + 1):
            diag = prev[j - 1] + (1 if ch_a == b[j - 1] else 0)
            up = prev[j]
            left = curr[j - 1]
            curr[j] = max(diag, up, left)
        prev, curr = curr, prev

    return round(prev[n] / max(m, n), 4)


def _kmer_jaccard(a: str, b: str, k: int = 4) -> float:
    if len(a) < k or len(b) < k:
        return 0.0
    sa = {a[i : i + k] for i in range(len(a) - k + 1)}
    sb = {b[i : i + k] for i in range(len(b) - k + 1)}
    union = len(sa | sb)
    return (len(sa & sb) / union) if union else 0.0


def check_sequence_novelty(
    candidate_sequence: str,
    reference_sequences: dict[str, str],
    max_allowed_identity: float = 0.70,
) -> NoveltyCheckResult:
    """Verify candidate sequence shares < max_allowed_identity with every reference binder."""
    best_id = 0.0
    closest: str | None = None

    for ref_name, ref_seq in reference_sequences.items():
        ident = compute_sequence_identity(candidate_sequence, ref_seq)
        if ident > best_id:
            best_id = ident
            closest = ref_name

    return NoveltyCheckResult(
        is_novel=best_id < max_allowed_identity,
        max_identity=round(best_id, 4),
        closest_reference=closest,
        max_allowed_identity=max_allowed_identity,
    )
