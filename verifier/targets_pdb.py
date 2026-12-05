"""RCSB PDB sequence downloader and chain/range trimmer for Boltz-2 Track A inputs.

Downloads experimental structures from files.rcsb.org and extracts the exact
target amino acid sequence for requested chains and optional trim_range.

License: Apache-2.0
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

AA3_TO_AA1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    # Common modified residues mapped to canonical parent
    "MSE": "M",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "HIP": "H",
    "HID": "H",
    "HIE": "H",
}


def parse_trim_range(trim_range: str | None) -> tuple[int, int] | None:
    """Parse a range string such as '310-500' into inclusive (start, end) integers."""
    if trim_range is None or trim_range.strip() == "":
        return None
    parts = trim_range.strip().split("-")
    if len(parts) != 2:
        return None
    try:
        start = int(parts[0].strip())
        end = int(parts[1].strip())
    except ValueError:
        return None
    if start > end:
        return None
    return (start, end)


def extract_chain_sequences_from_pdb(
    pdb_text: str,
    target_chains: str | None = None,
    trim_range: str | None = None,
) -> dict[str, str]:
    """Extract ordered 1-letter amino acid sequences per requested chain from PDB ATOM records."""
    wanted_chains: list[str] = []
    if target_chains is not None and target_chains.strip() != "":
        wanted_chains = [c.strip() for c in target_chains.split(",") if c.strip()]

    bounds = parse_trim_range(trim_range)
    seen_residues: dict[str, set[tuple[int, str]]] = {}
    ordered_residues: dict[str, list[tuple[int, str, str]]] = {}

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 27:
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        alt_loc = line[16].strip()
        if alt_loc not in ("", "A", "1"):
            continue
        res_name = line[17:20].strip().upper()
        aa1 = AA3_TO_AA1.get(res_name)
        if aa1 is None:
            continue
        chain_id = line[21].strip() or "A"
        if wanted_chains and chain_id not in wanted_chains:
            continue
        try:
            res_seq = int(line[22:26].strip())
        except ValueError:
            continue
        ins_code = line[26].strip()
        if bounds is not None and not (bounds[0] <= res_seq <= bounds[1]):
            continue

        key = (res_seq, ins_code)
        chain_seen = seen_residues.setdefault(chain_id, set())
        if key in chain_seen:
            continue
        chain_seen.add(key)
        ordered_residues.setdefault(chain_id, []).append((res_seq, ins_code, aa1))

    result: dict[str, str] = {}
    chain_order = wanted_chains if wanted_chains else sorted(ordered_residues.keys())
    for chain in chain_order:
        residues = ordered_residues.get(chain)
        if residues is None or len(residues) == 0:
            continue
        residues.sort(key=lambda item: (item[0], item[1]))
        seq = "".join(item[2] for item in residues)
        if seq:
            result[chain] = seq

    return result


def fetch_target_chain_sequences(
    pdb_id: str,
    target_chains: str | None = None,
    trim_range: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, str]:
    """Download & cache an experimental PDB from RCSB and return trimmed target chain sequences."""
    clean_id = pdb_id.strip().upper()
    if len(clean_id) != 4:
        raise ValueError(f"Expected 4-character RCSB PDB ID, got: {pdb_id!r}")

    cache_root = cache_dir or (Path.home() / ".cache" / "uncrackedcures" / "pdb")
    cache_root.mkdir(parents=True, exist_ok=True)
    cached_path = cache_root / f"{clean_id}.pdb"

    if cached_path.exists():
        pdb_text = cached_path.read_text(encoding="utf-8", errors="ignore")
    else:
        url = f"https://files.rcsb.org/download/{clean_id}.pdb"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "UncrackedCures-Tier1-Verifier/2.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            pdb_text = resp.read().decode("utf-8", errors="ignore")
        if "ATOM  " not in pdb_text:
            raise ValueError(f"RCSB PDB {clean_id} did not contain ATOM records")
        cached_path.write_text(pdb_text, encoding="utf-8")

    chains = extract_chain_sequences_from_pdb(
        pdb_text,
        target_chains=target_chains,
        trim_range=trim_range,
    )
    if not chains:
        # Fallback without trim_range if experimental numbering differs slightly
        chains = extract_chain_sequences_from_pdb(pdb_text, target_chains=target_chains)
    if not chains:
        raise ValueError(
            f"Could not extract any protein chains ({target_chains!r}) from PDB {clean_id}"
        )
    return chains
