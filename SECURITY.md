# Security & Biosecurity Policy

UncrackedCures takes **application security** and **biological safety (biosecurity)** seriously across both the open SDK/verifier and the hosted discovery commons.

## Reporting a Vulnerability or Biosecurity Concern

**Please do NOT open a public GitHub issue for exploitable security vulnerabilities or biosecurity screening bypasses.**

- Email **`security@uncrackedcures.org`** (see `https://uncrackedcures.org/.well-known/security.txt`)
- Or use GitHub **Private Vulnerability Reporting** under the **Security** tab of `SlipstreamAI/uncrackedcures-open`.
- Include reproduction steps, affected file/component, and severity estimate. We aim to acknowledge critical reports within 48 hours.

## Biosecurity Guardrails

- **Benign Human-Disease Scope Only:** Targets are strictly limited to *Homo sapiens* disease proteins and benign environmental enzymes (e.g., PETase). Pathogens, toxins, and dual-use enhancement targets are never accepted.
- **Fail-Closed Pre-Insert Screening:** The hosted registry screens Track A sequences synchronously before persistence (`HTTP 422 BIOSECURITY_BLOCKED`) and restricts Track B strictly to curated FDA/ChEMBL reference compounds, human cytokines, and curated HGNC loss-of-function gene symbols.
- **Human-Gated Physical Synthesis:** No AI or SDK script can auto-order DNA or protein synthesis. Every Tier 2 wet-lab cohort undergoes manual review and mandatory **IBBIS / SecureDNA** screening at accredited synthesis providers.
- **Cryptographic Verification:** Verifier manifests are signed with RFC 8032 **Ed25519** (`verifier/signing.py`) and verifiable offline against `https://uncrackedcures.org/.well-known/uncrackedcures-verifiers.json`.