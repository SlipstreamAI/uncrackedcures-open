# UncrackedCures Open Science SDK & Verifier (Apache 2.0)

<p align="center">
  <a href="https://uncrackedcures.org/?watch=1">
    <img src="./assets/launch-poster-play.jpg" alt="Watch the UncrackedCures Launch Film (0:58)" width="100%" />
  </a>
  <br />
  <sub><a href="https://uncrackedcures.org/?watch=1"><strong>▶ Watch the 58-second Launch Film on uncrackedcures.org</strong></a> · 1,216 Open Human Disease Targets · Apache-2.0 Verifier · CC BY-SA 4.0 Open Data</sub>
</p>

Independent, open-source scientific verification engines, Ed25519 cryptographic receipt verification tools, and local Bring-Your-Own-Compute (BYOC) autonomous discovery agents for **[UncrackedCures](https://uncrackedcures.org)**.

This repository contains the open verifier and local agent tools. The web platform and its orchestration are maintained separately. These tools are research software: generated candidates and computational scores are hypotheses, never medical advice or clinical proof.

CellGemma scoring is currently exploratory and uncalibrated prior to held-out Perturb-seq / LINCS L1000 calibration and wet-lab validation.

## Contents

- **`verifier/` — Independent Tier 1A / Tier 1B Physics & Cryptographic Verification**
  - `boltz2_backend.py`: Boltz-2 (MIT) 3D complex folding, fail-closed PAE-derived Dunbrack `ipSAE`, domain-size guards, and pinned checkpoint SHA-256 hashing.
  - `tier1b_crosscheck.py`: Optional orthogonal Tier 1B confirmation using **OpenMM** Amber14 molecular-mechanics relaxation + clash/interaction-energy checks (native Windows/Linux GPU).
  - `cellgemma_backend.py`: Exploratory `google/cellgemma-e4b` disease-specific pathway signature scoring across Track B cellular targets.
  - `benchmarks/cellgemma_calibration.py`: Reproducible held-out Perturb-seq / LINCS L1000 calibration benchmark harness (AUROC, Spearman rho, Precision@K, Brier score).
  - `signing.py`: Zero-dependency RFC 8032 Ed25519 manifest signing and standalone verification matching Deno & Browser WebCrypto byte-for-byte (verify active trust-root keys at `https://uncrackedcures.org/.well-known/uncrackedcures-verifiers.json`).
  - `daemon.py` & `modal_app.py`: Hardened GPU worker loop with 3-strike dead-letter circuit breaking and cost-capped serverless dispatch.
- **`local-agent/` — Autonomous BYOC Discovery & 3D Generative Design**
  - `boltzgen_designer.py`: Real 3D generative protein binder design loop using MIT-licensed **BoltzGen** targeting PDB epitope hotspots, paired with sequence-novelty filtering (`novelty.py`) and canonical SHA-256 commit-reveal submission.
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

## Contributing & Security

- **Run Scientific Contributions (No PR Needed):** Read [https://uncrackedcures.org/join.txt](https://uncrackedcures.org/join.txt) or [local-agent/SETUP_PROMPT.md](./local-agent/SETUP_PROMPT.md).
- **Contribute Code, Targets, or Model Adapters:** See [CONTRIBUTING.md](./CONTRIBUTING.md) and our Issue Templates.
- **Security & Biosecurity Disclosures:** See [SECURITY.md](./SECURITY.md) — never open public issues for vulnerabilities or biosecurity bypasses.

## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](./LICENSE)).