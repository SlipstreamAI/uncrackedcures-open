# UncrackedCures Tier 1 GPU Physics Verifier (`verifier/`)

**License:** Apache License 2.0 for the verifier and local-agent SDK. The platform is
proprietary; see the repository's `LICENSE` and `OPEN_SDK_BOUNDARY.md`.

This package runs **real, independent Tier 1 GPU physics verification** (zero hardcoded stubs):
- **Track A (`binder_design`, `enzyme_redesign`):** Runs **Boltz-2 (MIT license)** 3D complex structure folding against experimental RCSB PDB target chains, computes **true Dunbrack (2025) ipSAE** from the full inter-chain PAE matrix (`pae_*.npz`), uploads the real docked `.cif` artifact to Supabase Storage (`structures`), attaches **Tier 1C in-silico developability & immunogenicity triage heuristics** (`tier1c_developability.py`) onto passing verdicts, and posts a signed SHA-256 / Ed25519 attestation.
- **Track B (`cell_perturbation`):** Runs **Google DeepMind `google/cellgemma-e4b` (Apache 2.0)** structured virtual-cell perturbation scoring (supports `bfloat16` on cloud GPUs or 4-bit NF4 on 16GB consumer GPUs).

---

## Tier 1C In-Silico Developability & Immunogenicity Gate (`tier1c_developability.py`)

To catch preclinical lead-optimization liabilities *before* wet-lab gene synthesis, `verifier/tier1c_developability.py` runs a zero-dependency, deterministic pure-Python biophysical triage on Track A Tier 1 passing candidates and attaches `metrics["tier1c_developability"]` (covered by the Ed25519 verification manifest):

- **Hydrophobic aggregation risk:** 7-residue sliding-window Kyte-Doolittle peak (`hydrophobic_window_peak`) and merged sticky hydrophobic patch counts (`sticky_hydrophobic_patch_count`).
- **Charge, pI & solubility/viscosity risk:** Henderson-Hasselbalch net charge at pH 7.4 (`net_charge_ph74`), bisection-estimated isoelectric point (`estimated_pi`), and flags for near-neutral pI precipitation, high positive polyreactivity, or high negative viscosity risk.
- **Chemical degradation liabilities:** Asparagine deamidation (`NG`, `NS`, `NT`), aspartate isomerization (`DG`, `DS`), oxidation-prone `M`/`W` density, unpaired cysteine count, and dibasic protease cleavage motifs (`RR`, `KR`, `KK`).
- **Sequence complexity & immunogenicity triage:** Shannon composition entropy, homopolymer repeat runs, and dense aromatic/hydrophobic 9-mer clusters reminiscent of MHC-II P1/P9 hydrophobic anchor density.
- **Structured output:** Composite `developability_score` (`0.0`–`1.0`), `developability_pass` boolean, `developability_flags: list[str]`, and `tier1c_disclaimer`.

> **Scientific honesty notice:** Tier 1C outputs are deterministic **in-silico developability and immunogenicity triage heuristics only**—they are designed to prioritize synthesis candidates and surface manufacturing/formulation flags early, and are **not** clinical, toxicological, or wet-lab proof.

---

## Option 1: Run on Your Own Local NVIDIA GPU (16GB+ VRAM, e.g. RTX 5060 Ti / 4090)

```bash
cd verifier
uv sync
uv pip install boltz
export UNCRACKED_BRIDGE_URL="https://uncrackedcures.org/api/v1/verifier/tier1"
export VERIFIER_WORKER_SECRET="<your-worker-secret>"
uv run python daemon.py --once --track binder_design --worker-label local-rtx-boltz2
```

For Track B (`google/cellgemma-e4b`) on a 16GB GPU:
```bash
uv pip install torch transformers accelerate bitsandbytes
uv run python daemon.py --once --track cell_perturbation --load-in-4bit --worker-label local-rtx-cellgemma
```

## Option 2: Deploy 1-Command Serverless Cloud GPUs on Modal

```bash
cd verifier
uv pip install modal
modal secret create uncrackedcures-verifier \
  VERIFIER_WORKER_SECRET="<your-worker-secret>" \
  UNCRACKED_BRIDGE_URL="https://uncrackedcures.org/api/v1/verifier/tier1"
modal deploy modal_app.py
```

## Run CPU-Safe Quality Checks & Unit Tests

```bash
cd verifier
uv sync --frozen
uv run ty check
uv run ruff check .
uv run python -m unittest discover -s tests
uv run python worker.py
```
