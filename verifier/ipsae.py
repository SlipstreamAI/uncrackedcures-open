"""Real biophysical & structural interface scoring utilities (zero hardcoded stubs).

Implements:
- True Dunbrack (2025) ipSAE (interface predicted Structure Alignment Error) from PAE matrices
- Pure-Python NumPy `.npy` / `.npz` reader for Boltz-2 `pae_*.npz` outputs
- Deterministic Kyte-Doolittle GRAVY & solubility developability estimator

License: Apache-2.0
"""

from __future__ import annotations

import ast
import io
import math
import struct
import zipfile
from pathlib import Path

KYTE_DOOLITTLE: dict[str, float] = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}


def compute_gravy(sequence: str) -> float:
    """Compute Kyte-Doolittle Grand Average of Hydropathy (GRAVY)."""
    seq = sequence.strip().upper()
    if not seq:
        return 0.0
    total = sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in seq)
    return round(total / len(seq), 4)


def compute_solubility_index(sequence: str) -> float:
    """Estimate solubility developability in [0.10, 0.98] from GRAVY & hydrophobic fraction."""
    seq = sequence.strip().upper()
    if not seq:
        return 0.10
    gravy = compute_gravy(seq)
    hydrophobic = sum(1 for aa in seq if aa in {"A", "V", "I", "L", "M", "F", "W", "Y"})
    hydro_frac = hydrophobic / len(seq)
    gravy_penalty = max(0.0, gravy + 0.15) * 0.42
    frac_penalty = max(0.0, hydro_frac - 0.38) * 1.15
    score = max(0.10, min(0.98, 0.94 - gravy_penalty - frac_penalty))
    return round(score, 4)


def _zhang_skolnick_d0(n_residues: int) -> float:
    """TM-score / ipSAE length-dependent scale factor d0(N)."""
    n_eff = max(n_residues, 27)
    d0 = 1.24 * ((n_eff - 15) ** (1.0 / 3.0)) - 1.8
    return max(1.0, d0)


def compute_dunbrack_ipsae(
    pae_matrix: list[list[float]],
    chain_a_len: int,
    chain_b_len: int,
    pae_cutoff: float = 10.0,
) -> float:
    """Compute true asymmetric-max Dunbrack ipSAE from a 2D inter-chain PAE matrix (Å).

    Args:
        pae_matrix: Square N x N matrix of predicted aligned errors in Ångströms,
            ordered as [chain A residues..., chain B residues...].
        chain_a_len: Number of residues in target chain(s) A.
        chain_b_len: Number of residues in designed binder chain B.
        pae_cutoff: PAE threshold in Ångströms (standard Dunbrack cutoff = 10.0 Å).

    Returns:
        ipSAE score in [0.0, 1.0].
    """
    total = chain_a_len + chain_b_len
    if chain_a_len <= 0 or chain_b_len <= 0 or len(pae_matrix) < total:
        return 0.0

    def _directional_max(src_start: int, src_end: int, dst_start: int, dst_end: int) -> float:
        best = 0.0
        for i in range(src_start, src_end):
            row = pae_matrix[i]
            if len(row) < dst_end:
                continue
            valid_errors = [row[j] for j in range(dst_start, dst_end) if row[j] < pae_cutoff]
            n_valid = len(valid_errors)
            if n_valid == 0:
                continue
            d0 = _zhang_skolnick_d0(n_valid)
            d0_sq = d0 * d0
            mean_ptm = sum(1.0 / (1.0 + (err * err) / d0_sq) for err in valid_errors) / n_valid
            if mean_ptm > best:
                best = mean_ptm
        return best

    a_to_b = _directional_max(0, chain_a_len, chain_a_len, total)
    b_to_a = _directional_max(chain_a_len, total, 0, chain_a_len)
    return round(max(a_to_b, b_to_a), 4)


def parse_npy_2d_float(raw_bytes: bytes) -> list[list[float]]:
    """Parse an uncompressed NumPy `.npy` v1.0/v2.0 2D float16/float32/float64 array."""
    stream = io.BytesIO(raw_bytes)
    magic = stream.read(6)
    if magic != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic header")
    major, _minor = struct.unpack("<BB", stream.read(2))
    if major == 1:
        header_len = struct.unpack("<H", stream.read(2))[0]
    elif major in (2, 3):
        header_len = struct.unpack("<I", stream.read(4))[0]
    else:
        raise ValueError(f"Unsupported .npy version: {major}")

    header_str = stream.read(header_len).decode("latin1").strip()
    header = ast.literal_eval(header_str)
    if not isinstance(header, dict):
        raise ValueError("Malformed .npy header dict")

    descr = str(header["descr"])
    shape = header["shape"]
    fortran_order = bool(header.get("fortran_order", False))
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError(f"Expected 2D PAE array, got shape={shape!r}")
    rows, cols = int(shape[0]), int(shape[1])

    endian = ">" if descr.startswith(">") else "<"
    code = descr[1:] if descr[0] in ("<", ">", "=", "|") else descr
    fmt_map = {"f2": ("e", 2), "f4": ("f", 4), "f8": ("d", 8)}
    if code not in fmt_map:
        raise ValueError(f"Unsupported .npy float dtype: {descr}")
    fmt_char, item_size = fmt_map[code]

    count = rows * cols
    data_bytes = stream.read(count * item_size)
    if len(data_bytes) < count * item_size:
        raise ValueError("Truncated .npy payload")
    flat = struct.unpack(f"{endian}{count}{fmt_char}", data_bytes)

    if fortran_order:
        return [
            [float(flat[c * rows + r]) for c in range(cols)]
            for r in range(rows)
        ]
    return [
        [float(flat[r * cols + c]) for c in range(cols)]
        for r in range(rows)
    ]


def read_pae_matrix_from_npz(npz_path: Path) -> list[list[float]]:
    """Extract the 2D `pae` matrix from a Boltz-2 `pae_*.npz` archive."""
    with zipfile.ZipFile(npz_path, "r") as zf:
        names = zf.namelist()
        target_name = next((n for n in names if "pae" in n.lower() and n.endswith(".npy")), None)
        if target_name is None:
            target_name = next((n for n in names if n.endswith(".npy")), None)
        if target_name is None:
            raise ValueError(f"No .npy arrays found inside {npz_path}")
        return parse_npy_2d_float(zf.read(target_name))


def compute_plddt_from_npz(npz_path: Path) -> float | None:
    """Compute mean pLDDT in [0, 1] from a Boltz-2 `plddt_*.npz` archive if present."""
    with zipfile.ZipFile(npz_path, "r") as zf:
        npy_name = next((n for n in zf.namelist() if n.endswith(".npy")), None)
        if npy_name is None:
            return None
        stream = io.BytesIO(zf.read(npy_name))
        if stream.read(6) != b"\x93NUMPY":
            return None
        major, _ = struct.unpack("<BB", stream.read(2))
        header_len = (
            struct.unpack("<H", stream.read(2))[0]
            if major == 1
            else struct.unpack("<I", stream.read(4))[0]
        )
        header = ast.literal_eval(stream.read(header_len).decode("latin1").strip())
        shape = header["shape"]
        total = math.prod(int(dim) for dim in shape)
        if total == 0:
            return None
        descr = str(header["descr"])
        endian = ">" if descr.startswith(">") else "<"
        code = descr[1:] if descr[0] in ("<", ">", "=", "|") else descr
        fmt_char, item_size = {"f2": ("e", 2), "f4": ("f", 4), "f8": ("d", 8)}[code]
        vals = struct.unpack(f"{endian}{total}{fmt_char}", stream.read(total * item_size))
        mean_val = sum(float(v) for v in vals) / total
        # Boltz-2 pLDDT may be in [0, 1] or [0, 100]; normalize to [0, 1]
        if mean_val > 1.0:
            mean_val /= 100.0
        return round(max(0.0, min(1.0, mean_val)), 4)
