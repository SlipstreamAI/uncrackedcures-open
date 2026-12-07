#!/usr/bin/env python3
"""Real 3D Generative Protein Binder Loop using MIT BoltzGen (#17).

Bridges UncrackedCures targets -> RCSB PDB/mmCIF -> BoltzGen all-atom diffusion +
BoltzIF inverse folding -> novelty guard (<70% sequence identity) -> deterministic
Tier 0 biophysics screen -> optional SHA-256 commit-reveal submission.

Example (Local RTX 5060 Ti / 4090 / A10G):
    python local-agent/boltzgen_designer.py --target egfr-ecd --num-designs 4 --budget 2

To also commit-reveal the top novel binder to UncrackedCures:
    export UNCRACKED_API_KEY="uc_live_..."
    python local-agent/boltzgen_designer.py --target egfr-ecd --num-designs 4 --budget 2 --submit

License: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from decimal import Decimal
from pathlib import Path
from typing import Any

from novelty import KNOWN_EGFR_CONTROLS, check_sequence_novelty

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_1: dict[str, str] = {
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
}
RESIDUE_NUM_RE = re.compile(r"(\d+)")


def _http_json(url: str, token: str | None = None, body: dict[str, Any] | None = None) -> Any:
    headers = {"User-Agent": "UncrackedCures-BoltzGen-Designer/1.0"}
    data: bytes | None = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body else "GET")
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_target_spec(base_url: str, slug: str) -> dict[str, Any]:
    """Fetch target specification from the UncrackedCures REST API."""
    payload = _http_json(f"{base_url.rstrip('/')}/api/v1/targets?q={slug}")
    for target in payload.get("targets", []):
        if str(target.get("slug")) == slug:
            return dict(target)
    raise RuntimeError(f"Target slug {slug!r} not found at {base_url}")


def fetch_trimmed_target_pdb(
    pdb_id: str,
    chain_id: str,
    trim_range: str | None,
    dest_path: Path,
) -> tuple[Path, list[int]]:
    """Download RCSB PDB structure, filter to target chain + trim range, return kept residue IDs."""
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    with urllib.request.urlopen(url, timeout=45) as resp:
        raw_pdb = resp.read().decode("utf-8", errors="replace")

    lo, hi = (None, None)
    if trim_range and "-" in trim_range:
        parts = trim_range.split("-", 1)
        lo, hi = int(parts[0].strip()), int(parts[1].strip())

    kept_lines: list[str] = []
    kept_resnums: set[int] = set()
    for line in raw_pdb.splitlines():
        if not line.startswith("ATOM  "):
            continue
        ch = line[21:22].strip()
        if ch != chain_id:
            continue
        resnum_str = line[22:26].strip()
        if not resnum_str.lstrip("-").isdigit():
            continue
        resnum = int(resnum_str)
        if lo is not None and hi is not None and not (lo <= resnum <= hi):
            continue
        kept_lines.append(line)
        kept_resnums.add(resnum)

    if not kept_lines:
        raise RuntimeError(
            f"No ATOM records matched PDB {pdb_id} chain {chain_id} trim={trim_range}"
        )
    kept_lines.append("END")
    dest_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    return dest_path, sorted(kept_resnums)


def build_boltzgen_design_yaml(
    target_file_name: str,
    chain_id: str,
    min_length: int,
    max_length: int,
    hotspot_residue_indices: list[int],
) -> str:
    """Build a valid MIT BoltzGen YAML specification targeting hotspot residues."""
    lines = [
        "entities:",
        "  - protein:",
        "      id: G",
        f"      sequence: {min_length}..{max_length}",
        "  - file:",
        f"      path: {target_file_name}",
        "      include:",
        "        - chain:",
        f"            id: {chain_id}",
    ]
    if hotspot_residue_indices:
        hotspot_csv = ",".join(str(idx) for idx in hotspot_residue_indices)
        lines.extend(
            [
                "      binding_types:",
                "        - chain:",
                f"            id: {chain_id}",
                f'            binding: "{hotspot_csv}"',
            ]
        )
    return "\n".join(lines) + "\n"


def map_hotspots_to_trimmed_indices(
    epitope_hotspots: list[str],
    kept_resnums: list[int],
) -> list[int]:
    """Map PDB hotspot labels (e.g. 'D355', 'K443') into BoltzGen 1-indexed chain positions."""
    pos_map = {resnum: idx + 1 for idx, resnum in enumerate(kept_resnums)}
    mapped: list[int] = []
    for label in epitope_hotspots:
        m = RESIDUE_NUM_RE.search(label)
        if not m:
            continue
        resnum = int(m.group(1))
        if resnum in pos_map:
            mapped.append(pos_map[resnum])
    return sorted(set(mapped))


def _parse_cif_residues(cif_path: Path) -> list[tuple[str, str, str]]:
    """Return ordered `(chain_id, seq_id, aa1)` residues from an mmCIF `_atom_site` table."""
    residues: list[tuple[str, str, str]] = []
    seen_res: set[tuple[str, str]] = set()
    atom_cols: list[str] = []
    in_atom_site = False

    for raw in cif_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line == "loop_":
            atom_cols = []
            in_atom_site = False
            continue
        if line.startswith("_atom_site."):
            in_atom_site = True
            atom_cols.append(line.split(".", 1)[1])
            continue
        if in_atom_site and line.startswith(("ATOM ", "HETATM ")):
            fields = line.split()
            if len(fields) < len(atom_cols):
                continue
            col_map = dict(zip(atom_cols, fields, strict=False))
            ch = col_map.get("auth_asym_id") or col_map.get("label_asym_id") or ""
            seq_id = col_map.get("label_seq_id") or col_map.get("auth_seq_id") or ""
            comp = col_map.get("label_comp_id") or col_map.get("auth_comp_id") or ""
            key = (ch, seq_id)
            if ch and seq_id and key not in seen_res and comp in AA3_TO_1:
                seen_res.add(key)
                residues.append((ch, seq_id, AA3_TO_1[comp]))
        elif in_atom_site and line.startswith("#"):
            in_atom_site = False

    return residues


def extract_chain_sequence_from_cif(cif_path: Path, chain_id: str = "G") -> str | None:
    """Extract 1-letter amino acid sequence of a specific chain `chain_id` from a `.cif`."""
    seq = "".join(aa for ch, _seq_id, aa in _parse_cif_residues(cif_path) if ch == chain_id)
    return seq if seq else None


def extract_designed_sequence_from_cif(
    cif_path: Path,
    preferred_chain_id: str = "G",
    fallback_chain_id: str = "A",
) -> str | None:
    """Extract the designed binder sequence from a BoltzGen `.cif` (and optional `.npz` mask).

    MIT BoltzGen 0.3.2 re-letters output chains sequentially (`A`, `B`, ...) in YAML entity
    order regardless of the input `id: G` label, and writes a sibling `.npz` containing
    `design_mask` aligned 1:1 with the residues. Resolution order:
      1. Exact `preferred_chain_id` if present in `_atom_site`.
      2. Sibling `<cif>.npz` `design_mask` (when length matches parsed residues).
      3. `fallback_chain_id` (Entity 0 -> chain `A` from `build_boltzgen_design_yaml`).
    """
    residues = _parse_cif_residues(cif_path)
    if not residues:
        return None

    preferred_seq = "".join(aa for ch, _sid, aa in residues if ch == preferred_chain_id)
    if preferred_seq:
        return preferred_seq

    npz_path = cif_path.with_suffix(".npz")
    if npz_path.exists():
        try:
            import numpy as np  # optional at test time; always present in BoltzGen venv

            with np.load(npz_path) as data:
                if "design_mask" in data:
                    mask = data["design_mask"]
                    if len(mask) == len(residues):
                        masked_seq = "".join(
                            aa
                            for (_ch, _sid, aa), flag in zip(residues, mask, strict=True)
                            if float(flag) > 0.5
                        )
                        if masked_seq:
                            return masked_seq
        except Exception:
            pass

    fallback_seq = "".join(aa for ch, _sid, aa in residues if ch == fallback_chain_id)
    return fallback_seq if fallback_seq else None


def _select_design_cifs(out_dir: Path, spec_stem: str) -> list[Path]:
    """Select only completed designed `.cif` outputs from the highest-priority BoltzGen stage."""
    stage_dirs = (
        out_dir / "final_ranked_designs",
        out_dir / "final_designs",
        out_dir / "intermediate_designs_inverse_folded",
    )
    for stage_dir in stage_dirs:
        if stage_dir.is_dir():
            stage_cifs = sorted(stage_dir.rglob("*.cif"))
            if stage_cifs:
                return stage_cifs

    # Fallback for custom/single-step runs: exclude the un-designed root spec CIF
    spec_cif = (out_dir / f"{spec_stem}.cif").resolve()
    return [
        p
        for p in sorted(out_dir.rglob("*.cif"))
        if p.resolve() != spec_cif
    ]


TOXIN_SCREEN_PATTERNS = (
    re.compile(r"EA[ALIV]R[FIY][A-Z]{0,35}W[A-Z]{2}S"),
    re.compile(r"HE[LIVMNTF]H[A-Z]{2}H.{12,85}E[A-Z]{2}[YF]|HE[FG]H[A-Z]{2}H[A-Z]{2}G[A-Z]{2}H"),
    re.compile(r"RKKRSTS[A-Z]{2}PTVP|FFDIGGSVSAGF"),
    re.compile(r"HG[TS][A-Z]{10,45}[FY][IVL]STS.{15,65}E[A-Z]E|RADSRPPDEIK"),
    re.compile(r"YGG[IVL]T[A-Z]{2}N|K[KT]NVTVQELD"),
    re.compile(r"C[A-Z]{2,6}C[A-Z]{3,12}C[A-Z]{1,8}C[A-Z]{2,14}CC|CC[A-Z]{2,6}C[A-Z]{2,8}C[A-Z]{2,8}C"),
    re.compile(r"GIGAVLKVLTTGLPALISWI|[ECSA]CTGLAWEWWR|TGLAWEWWR"),
    re.compile(r"[RK]ERRRKKRGLFGAIAGFIE|RRRKKRGLFGAIAGFIE|GAAIGLAWIPYFGPAAE|LAGA[LV]AIGIATAAQITA"),
)


def passes_local_biosecurity_screen(seq: str) -> bool:
    upper = seq.strip().upper()
    if any(pat.search(upper) for pat in TOXIN_SCREEN_PATTERNS):
        return False
    cys = upper.count("C")
    if (12 <= len(upper) < 30 and cys >= 4) or (len(upper) >= 30 and cys / len(upper) > 0.15):
        return False
    return True


def canonical_json_str(value: Any) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
        if value == 0:
            return "0"
        magnitude = abs(value)
        if 1e-6 <= magnitude < 1e21:
            txt = format(Decimal(repr(value)), "f")
            return txt.rstrip("0").rstrip(".") if "." in txt else txt
        mantissa, exponent = repr(value).lower().split("e")
        mantissa = mantissa.removesuffix(".0")
        power = int(exponent)
        return f"{mantissa}e{'+' if power >= 0 else ''}{power}"
    if isinstance(value, list):
        return "[" + ",".join(canonical_json_str(item) for item in value) + "]"
    if isinstance(value, dict):
        keys = sorted(value, key=lambda key: str(key).encode("utf-16be"))
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + canonical_json_str(value[key])
            for key in keys
        ) + "}"
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def compute_commit_hash(payload: dict[str, Any], salt: str, contributor_id: str) -> str:
    preimage = f"{canonical_json_str(payload)}:{salt}:{contributor_id}"
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


def run_boltzgen_design(
    spec_yaml_path: Path,
    out_dir: Path,
    num_designs: int = 4,
    budget: int = 2,
    boltzgen_bin: str | None = None,
    use_kernels: bool = False,
    disallowed_aa: str | None = None,
    cache_dir: str | None = None,
    steps: tuple[str, ...] = ("design", "inverse_folding"),
) -> list[tuple[Path, str]]:
    """Invoke MIT BoltzGen CLI and return list of `(cif_path, designed_sequence)` tuples."""
    exe = boltzgen_bin or shutil.which("boltzgen")
    if not exe:
        raise RuntimeError(
            "BoltzGen CLI not found. Install in a Python 3.11+ CUDA venv (`pip install boltzgen`)."
        )

    cmd = [
        exe,
        "run",
        str(spec_yaml_path),
        "--output",
        str(out_dir),
        "--protocol",
        "protein-anything",
        "--num_designs",
        str(num_designs),
        "--budget",
        str(budget),
        "--devices",
        "1",
        "--num_workers",
        "0",
        "--use_kernels",
        "true" if use_kernels else "false",
        "--no_subprocess",
    ]
    if steps:
        cmd.append("--steps")
        cmd.extend(steps)
    if disallowed_aa:
        cmd.extend(["--inverse_fold_avoid", disallowed_aa])
    if cache_dir:
        cmd.extend(["--cache", cache_dir])

    proc = subprocess.run(cmd, check=False, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"BoltzGen exited with status {proc.returncode}")

    results: list[tuple[Path, str]] = []
    prioritized = _select_design_cifs(out_dir, spec_yaml_path.stem)
    seen_seqs: set[str] = set()
    for cif in prioritized:
        seq = extract_designed_sequence_from_cif(
            cif, preferred_chain_id="G", fallback_chain_id="A"
        )
        if seq and seq not in seen_seqs and all(ch in CANONICAL_AA for ch in seq):
            seen_seqs.add(seq)
            results.append((cif, seq))
    return results


def submit_novel_candidate(
    base_url: str,
    api_key: str,
    target_id: str,
    sequence: str,
    design_method: str,
    *,
    recipe_id: str | None = None,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run canonical SHA-256 commit-reveal + Tier 0 sweep for a novel designed binder."""
    me = _http_json(f"{base_url.rstrip('/')}/api/v1/contributors/me", token=api_key)
    contrib = me.get("contributor") or {}
    contributor_id = str(contrib.get("id") or "")
    if not contributor_id:
        raise RuntimeError("Could not resolve contributor_id from /api/v1/contributors/me")

    payload = {"sequence": sequence}
    salt = f"boltzgen-{secrets.token_hex(12)}"
    commit_hash = compute_commit_hash(payload, salt, contributor_id)

    commit_res = _http_json(
        f"{base_url.rstrip('/')}/api/v1/commits",
        token=api_key,
        body={"target_id": target_id, "commit_hash": commit_hash},
    )
    commit_id = str((commit_res.get("commit") or {}).get("id") or "")
    if not commit_id:
        raise RuntimeError(f"Commit failed: {commit_res}")

    reveal_body: dict[str, Any] = {
        "commit_id": commit_id,
        "payload": payload,
        "salt": salt,
        "design_method": design_method,
    }
    if recipe_id:
        reveal_body["recipe_id"] = recipe_id
    if run_metadata:
        reveal_body["run_metadata"] = run_metadata

    reveal_res = _http_json(
        f"{base_url.rstrip('/')}/api/v1/submissions/reveal",
        token=api_key,
        body=reveal_body,
    )
    # Trigger immediate Tier 0 deterministic biophysics sweep
    _http_json(
        f"{base_url.rstrip('/')}/api/v1/verifier/process",
        token=api_key,
        body={"limit": 5},
    )
    return dict(reveal_res)


def main() -> int:
    parser = argparse.ArgumentParser(description="UncrackedCures BoltzGen 3D Binder Designer")
    parser.add_argument("--base-url", default="https://uncrackedcures.org")
    parser.add_argument("--target", default="egfr-ecd", help="Target slug")
    parser.add_argument("--num-designs", type=int, default=4)
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--boltzgen-bin", default=None)
    parser.add_argument("--cache-dir", default=os.environ.get("BOLTZGEN_CACHE"))
    parser.add_argument(
        "--out-dir", default=None, help="Optional directory to persist BoltzGen outputs"
    )
    parser.add_argument("--max-identity", type=float, default=0.70)
    parser.add_argument("--recipe-id", default=os.environ.get("UNCRACKED_RECIPE_ID"))
    parser.add_argument("--submit", action="store_true", help="Commit-reveal top novel binder")
    args = parser.parse_args()
    started_at = time.monotonic()

    target = fetch_target_spec(args.base_url, args.target)
    pdb_id = str(target.get("pdb_id") or "")
    chain_id = str(target.get("target_chains") or "A").split(",")[0].strip()
    ref_meta = target.get("reference_metadata") or {}
    constraints = target.get("constraints") or {}
    controls = target.get("benchmark_controls") or {}

    if not pdb_id:
        print(f"ERROR: Target {args.target} has no PDB structure.", file=sys.stderr)
        return 1

    min_len = int(constraints.get("min_length", 55))
    max_len = min(int(constraints.get("max_length", 95)), 110)
    disallowed = set(constraints.get("disallowed_aa") or [])
    hotspots = [str(h) for h in (controls.get("epitope_hotspots") or [])]

    def _run_in_work_dir(work: Path) -> list[tuple[Path, str]]:
        work.mkdir(parents=True, exist_ok=True)
        pdb_path, kept_resnums = fetch_trimmed_target_pdb(
            pdb_id, chain_id, ref_meta.get("trim_range"), work / "target.pdb"
        )
        hotspot_indices = map_hotspots_to_trimmed_indices(hotspots, kept_resnums)
        yaml_text = build_boltzgen_design_yaml(
            pdb_path.name, chain_id, min_len, max_len, hotspot_indices
        )
        spec_path = work / "binder_spec.yaml"
        spec_path.write_text(yaml_text, encoding="utf-8")
        print(
            f"[boltzgen] Target {args.target} "
            f"({pdb_id} chain {chain_id}, hotspots={hotspot_indices})"
        )

        return run_boltzgen_design(
            spec_path,
            work / "boltzgen_out",
            num_designs=args.num_designs,
            budget=args.budget,
            boltzgen_bin=args.boltzgen_bin,
            disallowed_aa="".join(sorted(disallowed)) or None,
            cache_dir=args.cache_dir,
        )

    if args.out_dir:
        designed = _run_in_work_dir(Path(args.out_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="uncracked_boltzgen_") as tmpdir:
            designed = _run_in_work_dir(Path(tmpdir))

    reference_controls: dict[str, str] = {}
    if args.target == "egfr-ecd":
        reference_controls.update(KNOWN_EGFR_CONTROLS)
    for ctrl_key in ("positive_control_sequence", "negative_control_sequence"):
        ctrl_val = controls.get(ctrl_key)
        if isinstance(ctrl_val, str) and len(ctrl_val) >= 20:
            reference_controls[ctrl_key] = ctrl_val.strip().upper()

    novel_candidates: list[dict[str, Any]] = []
    for cif_path, seq in designed:
        if any(aa in seq for aa in disallowed):
            continue
        if not (min_len <= len(seq) <= max_len):
            continue
        if not passes_local_biosecurity_screen(seq):
            continue
        nov = check_sequence_novelty(
            seq, reference_controls, max_allowed_identity=args.max_identity
        )
        if nov.is_novel:
            novel_candidates.append(
                {
                    "sequence": seq,
                    "length": len(seq),
                    "max_identity": nov.max_identity,
                    "closest_reference": nov.closest_reference,
                    "source_cif": cif_path.name,
                }
            )

    print(json.dumps({"target": args.target, "novel_candidates": novel_candidates}, indent=2))
    if args.submit and novel_candidates:
        api_key = os.environ.get("UNCRACKED_API_KEY", "").strip()
        if not api_key:
            print("ERROR: --submit requires UNCRACKED_API_KEY in environment.", file=sys.stderr)
            return 2
        best = novel_candidates[0]
        res = submit_novel_candidate(
            args.base_url,
            api_key,
            str(target["id"]),
            str(best["sequence"]),
            design_method="BoltzGen 0.3.2 All-Atom Diffusion (Local GPU)",
            recipe_id=args.recipe_id,
            run_metadata={
                "generator_model": "BoltzGen-0.3.2",
                "local_candidates_tried": max(1, len(designed)),
                "wall_clock_seconds": round(max(0.0, time.monotonic() - started_at), 2),
            },
        )
        print("[boltzgen] Submitted novel candidate:", json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
