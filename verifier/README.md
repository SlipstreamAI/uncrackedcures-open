# UncrackedCures Tier 1 GPU Physics Verifier (`verifier/`)

**License:** Apache License 2.0 for the verifier and local-agent SDK. The platform is
proprietary; see the repository's `LICENSE` and `OPEN_SDK_BOUNDARY.md`.

This package runs **real, independent Tier 1 GPU physics verification** (zero hardcoded stubs):
- **Track A (`binder_design`, `enzyme_redesign`):** Runs **Boltz-2 (MIT license)** 3D complex structure folding against experimental RCSB PDB target chains, computes **true Dunbrack (2025) ipSAE** from the full inter-chain PAE matrix (`pae_*.npz`), uploads the real docked `.cif` artifact to Supabase Storage (`structures`), and posts a signed SHA-256 attestation.
- **Track B (`cell_perturbation`):** Runs **Google DeepMind `google/cellgemma-e4b` (Apache 2.0)** structured virtual-cell perturbation scoring (supports `bfloat16` on cloud GPUs or 4-bit NF4 on 16GB consumer GPUs).

---

## Option 1: Run on Your Own Local NVIDIA GPU (16GB+ VRAM, e.g. RTX 5060 Ti / 4090)

```bash
cd verifier
uv sync
uv pip install boltz
export UNCRACKED_BRIDGE_URL="https://uncrackedcures.vercel.app/api/v1/verifier/tier1"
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
  UNCRACKED_BRIDGE_URL="https://uncrackedcures.vercel.app/api/v1/verifier/tier1"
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
