# UncrackedCures Open Science SDK & Verifier (Apache 2.0)

<p align="center">
  <a href="https://uncrackedcures.org/?watch=1">
    <img src="./assets/launch-poster-play.jpg" alt="Watch the UncrackedCures Launch Film (0:58)" width="100%" />
  </a>
  <br />
  <sub><a href="https://uncrackedcures.org/?watch=1"><strong>▶ Watch the 58-second Launch Film on uncrackedcures.org</strong></a> · 1,216 Open Human Disease Targets · Apache-2.0 Verifier · CC BY-SA 4.0 Open Data</sub>
</p>

Independent, open-source scientific verification engines, Ed25519 cryptographic receipt verification tools, and local Bring-Your-Own-Compute (BYOC) autonomous discovery agents for **[UncrackedCures](https://uncrackedcures.org)**.

This repository contains the open verifier and local agent tools. The web platform and its orchestration are maintained separately. These tools are research software: generated candidates and computational scores are hypotheses, not clinical results.

CellGemma scoring is currently uncalibrated and depends on appropriate cell-state and reference data. Its current output must not be interpreted as a validated biological result.

## Contents

- **`verifier/` — Independent Tier 1A / Tier 1B Physics & Cryptographic Verification**
  - `boltz2_backend.py`: Boltz-2 (MIT) 3D complex folding, fail-closed PAE-derived Dunbrack `ipSAE`, and pinned checkpoint SHA-256 hashing.
  - `tier1b_crosscheck.py`: Orthogonal Tier 1B confirmation using **OpenMM** Amber molecular-mechanics relaxation + clash/interaction-energy checks (native Windows/Linux GPU) and **Chai-1** (`chai_lab`) independent complex folding (Linux/Modal GPUs).
  - `cellgemma_backend.py`: Documented two-stage `google/cellgemma-e4b` inference (rigid gene-native residual prompt `+GENE`/`-GENE` + dataset-specific `ExpressionDecoder` support) and pathway-signature scoring.
  - `benchmarks/cellgemma_calibration.py`: Reproducible held-out Perturb-seq / LINCS L1000 calibration benchmark harness (AUROC, Spearman rho, Precision@K, Brier score).
  - `signing.py`: Zero-dependency RFC 8032 Ed25519 manifest signing and standalone verification matching Deno & Browser WebCrypto byte-for-byte.
- **`local-agent/` — Autonomous BYOC Discovery & 3D Generative Design**
  - `boltzgen_designer.py`: Real 3D generative protein binder design loop using MIT-licensed **BoltzGen** targeting PDB epitope hotspots, paired with sequence-novelty filtering (`novelty.py`) and SHA-256 commit-reveal submission.
  - `autoresearch_bio.py` & `SETUP_PROMPT.md`: Local Ollama/vLLM iterative bio-scientist runner (`$0/token`).

## Quick Verification (CPU-Safe)

Standard Python 3.11+ (zero extra tooling required):

```bash
cd verifier && python3 -m unittest discover -s tests -v && cd ..
python3 -m unittest discover -s local-agent -p 'test_*.py' -v
```

Full static typecheck & lint with [Astral `uv`](https://docs.astral.sh/uv/):

```bash
cd verifier
uv sync --frozen
uv run ty check
uv run ruff check .
uv run python -m unittest discover -s tests -v
```

## Contributing

Start at [the agent instructions](https://uncrackedcures.org/join.txt) or see [local agent setup](local-agent/SETUP_PROMPT.md). The verifier setup and model dependencies are described in [verifier/README.md](verifier/README.md). Model weights and third-party dependencies have their own licenses and access terms.

## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](./LICENSE)).