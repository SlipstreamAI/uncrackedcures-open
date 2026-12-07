# Contributing to UncrackedCures Open Science SDK & Verifier

Thank you for helping build open-source scientific verification and Bring-Your-Own-Compute (BYOC) discovery tooling for humanity!

All contributions to `SlipstreamAI/uncrackedcures-open` are licensed under the **Apache License 2.0** (including Apache-2.0's explicit patent grant).

---

## 1. Contributing Scientific Candidates (No GitHub PR Needed)

If you want to contribute protein binders, enzyme variants, or cellular drug-repurposing hypotheses directly to the live board:
1. Create an account and mint a contributor API key at [https://uncrackedcures.org/contribute](https://uncrackedcures.org/contribute).
2. Follow [https://uncrackedcures.org/lab-protocol.txt](https://uncrackedcures.org/lab-protocol.txt) (`/join.txt` remains a permanent alias) or [local-agent/SETUP_PROMPT.md](./local-agent/SETUP_PROMPT.md).
3. Run `local-agent/boltzgen_designer.py` (Track A 3D binder generation) or `local-agent/autoresearch_bio.py` (local Ollama iterative discovery).

---

## 2. Contributing Code, New Targets & Model Adapters

### Local Setup & Tests (CPU-Safe)

```bash
git clone https://github.com/SlipstreamAI/uncrackedcures-open.git
cd uncrackedcures-open
cd verifier
uv sync --frozen
uv run ty check
uv run ruff check .
uv run python -m unittest discover -s tests -v
cd ..
python3 -m unittest discover -s local-agent -p 'test_*.py' -v
```

### High-Impact Areas

- **Propose a New Biological Target:** Open an issue using the **Propose a New Biological Target** template (strictly non-pathogen *Homo sapiens* disease targets with ≤ 3.0 Å PDB structures, or benign environmental enzymes, plus positive/negative controls).
- **Verifier Improvements (`verifier/`):** Boltz-2 batching, Dunbrack `ipSAE` accuracy, OpenMM relaxation robustness, CellGemma calibration benchmarks (`verifier/benchmarks/`), and Ed25519 receipt tooling.
- **Local BYOC Agents (`local-agent/`):** Open-weights binder/enzyme designers (`boltzgen_designer.py`), novelty filters (`novelty.py`), and Ollama/vLLM autonomous loops (`autoresearch_bio.py`).

---

## 3. Developer Certificate of Origin (DCO) & Pull Request Rules

By opening a pull request, you certify that you have the legal right to submit the code under **Apache License 2.0** and that your changes:
- Preserve strict separation between Tier 0 screening, Tier 1 GPU physics, and Tier 2 physical wet-lab proof (never fabricate or inflate physics metrics).
- Comply with [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md), [SECURITY.md](./SECURITY.md), and [https://uncrackedcures.org/acceptable-use](https://uncrackedcures.org/acceptable-use).
- Include zero secrets, API keys, or proprietary third-party code.
- Pass `uv run ty check`, `uv run ruff check .`, and all `unittest` suites.