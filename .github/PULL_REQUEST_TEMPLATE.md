## Summary

<!-- Describe what this PR changes in verifier/ or local-agent/ -->

## Verification Checklist

- [ ] `cd verifier && uv run ty check` passes
- [ ] `cd verifier && uv run ruff check .` passes
- [ ] `cd verifier && uv run python -m unittest discover -s tests -v` passes
- [ ] `python3 -m unittest discover -s local-agent -p 'test_*.py' -v` passes
- [ ] Preserves strict Tier 0 / Tier 1 / Tier 2 scientific honesty (zero fabricated scores)
- [ ] Complies with `SECURITY.md`, `CODE_OF_CONDUCT.md`, and Apache-2.0 DCO licensing