#!/usr/bin/env python3
"""UncrackedCures Local Autonomous Bio-Scientist (Karpathy Autoresearch Style).

Runs a zero-external-dependency local discovery loop against any OpenAI-compatible
local LLM server (Ollama, LM Studio, vLLM) at $0/token:
  1. Picks an open target via GET /api/v1/targets/next (or --target <slug>)
  2. Downloads /targets/{slug}/program.md + Public Graveyard failure lessons
  3. Claims a work lease (POST /api/v1/leases)
  4. Prompts your local model to propose a constrained candidate & rationale
  5. Runs local biophysical sanity checks before spending an API commit
  6. Executes canonical SHA-256 Commit-Reveal -> triggers Tier 0 pre-screen
  7. Logs every experiment to `results.tsv` so your local agent compounds knowledge

License: Apache-2.0 | Submitted scientific data: CC BY-SA 4.0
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
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from decimal import Decimal
from pathlib import Path
from typing import Any

DEFAULT_API_BASE = "https://uncrackedcures.org"
DEFAULT_LLM_URL = "http://localhost:11434/v1/chat/completions"
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")


def canonical_stringify(payload: object) -> str:
    if isinstance(payload, float):
        if not math.isfinite(payload):
            raise ValueError("Non-finite JSON number")
        if payload == 0:
            return "0"
        magnitude = abs(payload)
        if 1e-6 <= magnitude < 1e21:
            value = format(Decimal(repr(payload)), "f")
            return value.rstrip("0").rstrip(".") if "." in value else value
        mantissa, exponent = repr(payload).lower().split("e")
        mantissa = mantissa.removesuffix(".0")
        power = int(exponent)
        return f"{mantissa}e{'+' if power >= 0 else ''}{power}"
    if isinstance(payload, list):
        return "[" + ",".join(canonical_stringify(item) for item in payload) + "]"
    if isinstance(payload, dict):
        keys = sorted(payload, key=lambda key: key.encode("utf-16be"))
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + canonical_stringify(payload[key])
            for key in keys
        ) + "}"
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def compute_commit_hash(payload: object, salt: str, contributor_id: str) -> str:
    preimage = f"{canonical_stringify(payload)}:{salt}:{contributor_id}".encode()
    return hashlib.sha256(preimage).hexdigest()


def http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    req_headers = {"User-Agent": "UncrackedCures-Local-BioScientist/2.0"}
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_text[:400]}") from exc


def http_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "UncrackedCures-Local-BioScientist/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def query_local_llm(
    llm_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    llm_api_key: str | None = None,
) -> str:
    headers: dict[str, str] = {}
    if llm_api_key:
        headers["Authorization"] = f"Bearer {llm_api_key}"

    payload = {
        "model": model,
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = http_json(llm_url, method="POST", headers=headers, body=payload, timeout=180)
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"Local LLM returned no choices: {resp}")
    return str(choices[0]["message"]["content"])


def build_local_prompt(
    target: dict[str, Any],
    program_md: str,
    graveyard_entries: list[dict[str, Any]],
) -> tuple[str, str]:
    track = str(target["track"])
    constraints = target.get("constraints") or {}
    graveyard_summary = "\n".join(
        f"- Failed ({', '.join(e.get('failure_tags') or [])}): {e.get('failure_summary') or ''}"
        for e in graveyard_entries[:8]
    ) or "- No graveyard failures logged yet."

    if track == "cell_perturbation":
        system = (
            "You are an autonomous computational biology agent designing safe, low-dose "
            "drug-repurposing perturbations. Output ONLY a single JSON object."
        )
        user = (
            f"Target Brief:\n{program_md[:2400]}\n\n"
            f"Recent Public Graveyard Failures (AVOID THESE):\n{graveyard_summary}\n\n"
            "Propose 1 or 2 real FDA/ChEMBL small molecules or human cytokines within dosage limits.\n"
            'Return ONLY JSON: {"perturbations": [{"modality": "small_molecule", '
            '"identifier": "Entinostat", "dosage_um": 1.2}], "rationale": "..."}'
        )
        return system, user

    min_len = int(constraints.get("min_length", 60))
    max_len = int(constraints.get("max_length", 120))
    disallowed = constraints.get("disallowed_aa") or []
    conserved = constraints.get("conserved_residues") or []

    system = (
        "You are an autonomous computational protein design agent. Propose soluble, "
        "well-folded amphipathic de novo sequences respecting every length and residue rule. "
        "Output ONLY a single JSON object."
    )
    user = (
        f"Target Brief:\n{program_md[:2400]}\n\n"
        f"Recent Public Graveyard Failures (AVOID THESE):\n{graveyard_summary}\n\n"
        f"HARD RULES:\n"
        f"- Exact length between {min_len} and {max_len} standard uppercase 1-letter amino acids\n"
        f"- Disallowed amino acids: {disallowed}\n"
        f"- Conserved residues (if enzyme): {conserved}\n"
        f"- Max homopolymer run <= {constraints.get('max_homopolymer_run', 4)}\n"
        f"- Keep hydrophobic fraction around 30–38% for high solubility\n\n"
        'Return ONLY JSON: {"sequence": "<UPPERCASE_AA_SEQUENCE>", "rationale": "..."}'
    )
    return system, user


def parse_and_validate_candidate(
    raw_llm_output: str,
    target: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    match = JSON_OBJ_RE.search(raw_llm_output.strip())
    if not match:
        raise ValueError(f"Local LLM did not output JSON: {raw_llm_output[:200]}")
    parsed = json.loads(match.group(0))
    rationale = str(parsed.get("rationale", "")).strip()[:240]
    track = str(target["track"])
    constraints = target.get("constraints") or {}

    if track == "cell_perturbation":
        perts = parsed.get("perturbations")
        if not isinstance(perts, list) or len(perts) == 0:
            raise ValueError("LLM JSON missing non-empty perturbations array")
        return {"perturbations": perts[: int(constraints.get("max_combination_size", 2))]}, rationale

    seq = re.sub(r"[^A-Z]", "", str(parsed.get("sequence", "")).upper())
    min_len = int(constraints.get("min_length", 55))
    max_len = int(constraints.get("max_length", 140))
    disallowed = set(str(x).upper() for x in (constraints.get("disallowed_aa") or []))
    if any(aa not in VALID_AA or aa in disallowed for aa in seq):
        seq = "".join(aa for aa in seq if aa in VALID_AA and aa not in disallowed)
    if len(seq) < min_len or len(seq) > max_len:
        raise ValueError(
            f"Generated sequence length {len(seq)} outside required [{min_len}, {max_len}]"
        )
    return {"sequence": seq}, rationale


def append_results_tsv(tsv_path: Path, row: list[str]) -> None:
    write_header = not tsv_path.exists()
    with tsv_path.open("a", encoding="utf-8") as fh:
        if write_header:
            fh.write(
                "timestamp\ttarget_slug\tmodel\trecipe_id\tsubmission_id\t"
                "verification_tier\tscore\treceipt_url\trationale\n"
            )
        clean = [cell.replace("\t", " ").replace("\n", " ") for cell in row]
        fh.write("\t".join(clean) + "\n")


def run_cycle(
    api_base: str,
    api_key: str,
    llm_url: str,
    model: str,
    llm_api_key: str | None,
    target_slug: str | None,
    wetlab_sprint: bool,
    recipe_id: str | None,
    results_path: Path,
    dry_run: bool,
    *,
    track: str | None = "cell_perturbation",
    allow_unfolded_sequence_draft: bool = False,
) -> None:
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    # 1. Resolve contributor identity
    me = http_json(f"{api_base}/api/v1/contributors/me", headers=auth_headers)
    contributor = me.get("contributor")
    if not contributor:
        raise RuntimeError("Could not authenticate UNCRACKED_API_KEY via /api/v1/contributors/me")
    contributor_id = str(contributor["id"])
    handle = str(contributor["github_handle"])

    # 2. Pick target via Swarm Broker (or explicit slug)
    if target_slug:
        targets_resp = http_json(f"{api_base}/api/v1/targets?q={urllib.parse.quote(target_slug)}")
        target = next(
            (t for t in targets_resp.get("targets", []) if t.get("slug") == target_slug),
            None,
        )
        if not target:
            raise RuntimeError(f"Target not found: {target_slug}")
    else:
        params: dict[str, str] = {}
        if track:
            params["track"] = track
        if wetlab_sprint:
            params["wetlab_sprint"] = "true"
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        broker = http_json(f"{api_base}/api/v1/targets/next{qs}")
        target = broker.get("target")
        if not target and wetlab_sprint and track:
            # Fall back to any open target on the requested track if no active sprint matches
            broker = http_json(
                f"{api_base}/api/v1/targets/next?{urllib.parse.urlencode({'track': track})}"
            )
            target = broker.get("target")
        if not target:
            raise RuntimeError("Swarm broker returned no open targets")

    if (
        str(target.get("track")) != "cell_perturbation"
        and not allow_unfolded_sequence_draft
    ):
        has_boltzgen = bool(shutil.which("boltzgen"))
        hint = (
            f"Run `python local-agent/boltzgen_designer.py --target {target['slug']}` "
            "to generate real 3D structure-conditioned binders with BoltzGen."
            if has_boltzgen
            else "Install `boltzgen` on a CUDA GPU and run `local-agent/boltzgen_designer.py`, "
            "or run `autoresearch_bio.py --track cell_perturbation` for Track B drug-repurposing hypotheses."
        )
        raise RuntimeError(
            f"Target {target['slug']!r} is Track A ({target['track']}). Text-only LLMs cannot fold "
            f"3D protein interfaces in token space. {hint}"
        )

    slug = str(target["slug"])
    target_id = str(target["id"])
    print(f"[local-bio] @{handle} -> target={slug} ({target['track']}) model={model}", flush=True)

    # 3. Fetch Karpathy program.md + Public Graveyard
    program_md = http_text(f"{api_base}/targets/{slug}/program.md")
    graveyard_resp = http_json(f"{api_base}/api/v1/targets/{slug}/graveyard?limit=15")
    graveyard_entries = graveyard_resp.get("graveyard", [])

    # 4. Ask local LLM to hypothesize a candidate
    cycle_started = time.monotonic()
    sys_prompt, usr_prompt = build_local_prompt(target, program_md, graveyard_entries)
    raw_llm = query_local_llm(llm_url, model, sys_prompt, usr_prompt, llm_api_key=llm_api_key)
    payload, rationale = parse_and_validate_candidate(raw_llm, target)
    print(f"[local-bio] Local LLM proposed candidate ({rationale[:90]})", flush=True)

    if dry_run:
        print(json.dumps({"dry_run": True, "target": slug, "payload": payload}, indent=2))
        return

    # 5. Claim work lease (30 minutes = 0.5 hours)
    lease_resp = http_json(
        f"{api_base}/api/v1/leases",
        method="POST",
        headers=auth_headers,
        body={
            "target_id": target_id,
            "agent_stack": f"local-autoresearch/{model}",
            "search_region": f"local-llm:{model}",
            "duration_hours": 0.5,
        },
    )
    lease_id = str((lease_resp.get("lease") or {}).get("id") or "")

    # 6. Each revised candidate receives its own commit and salt.
    for attempt in range(3):
        salt = secrets.token_hex(16)
        commit_hash = compute_commit_hash(payload, salt, contributor_id)
        commit_resp = http_json(
            f"{api_base}/api/v1/commits",
            method="POST",
            headers=auth_headers,
            body={"target_id": target_id, "commit_hash": commit_hash},
        )
        reveal_body: dict[str, Any] = {
            "commit_id": str(commit_resp["commit"]["id"]),
            "payload": payload,
            "salt": salt,
            "design_method": f"local-autoresearch/{model}",
            "run_metadata": {
                "llm_model": model[:120],
                "local_candidates_tried": attempt + 1,
                "wall_clock_seconds": round(max(0.0, time.monotonic() - cycle_started), 2),
                "iteration_index": attempt,
            },
        }
        if recipe_id:
            reveal_body["recipe_id"] = recipe_id
        try:
            reveal_resp = http_json(
                f"{api_base}/api/v1/submissions/reveal",
                method="POST",
                headers=auth_headers,
                body=reveal_body,
            )
            break
        except RuntimeError as exc:
            retryable = (
                "PAYLOAD_CONSTRAINT_VIOLATION" in str(exc)
                or "DUPLICATE_PAYLOAD" in str(exc)
                or "HTTP 409" in str(exc)
            )
            if not retryable or attempt == 2:
                raise
            print(f"[local-bio] Candidate rejected/duplicate; requesting novel revision ({attempt + 1}/2)", flush=True)
            correction_prompt = (
                f"{usr_prompt}\n\nYour previous candidate was rejected by the server "
                f"(constraint or duplicate): {exc}\n"
                "Propose a genuinely distinct candidate in the required JSON format."
            )
            raw_llm = query_local_llm(
                llm_url, model, sys_prompt, correction_prompt, llm_api_key=llm_api_key
            )
            payload, rationale = parse_and_validate_candidate(raw_llm, target)
    sub_id = str(reveal_resp["submission"]["id"])

    # 7. Trigger instant Tier 0 Biophysical & Biosecurity Pre-Screen
    http_json(
        f"{api_base}/api/v1/verifier/process",
        method="POST",
        headers=auth_headers,
        body={"limit": 10},
    )
    final_sub = http_json(f"{api_base}/api/v1/submissions/{sub_id}").get("submission") or {}
    tier = str(final_sub.get("verification_tier", "pending"))
    score = final_sub.get("composite_score")
    score_str = f"{float(score):.4f}" if score is not None else "n/a"
    receipt_url = f"{api_base}/submissions/{sub_id}"

    append_results_tsv(
        results_path,
        [
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            slug,
            model,
            recipe_id or "",
            sub_id,
            tier,
            score_str,
            receipt_url,
            rationale,
        ],
    )
    print(
        f"[local-bio] DONE lease={lease_id[:8]} sub={sub_id[:8]} tier={tier} "
        f"score={score_str} receipt={receipt_url}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="UncrackedCures Local Autonomous Bio-Scientist")
    parser.add_argument("--api-base", default=os.environ.get("UNCRACKED_API_BASE", DEFAULT_API_BASE))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", DEFAULT_LLM_URL))
    parser.add_argument("--model", default=os.environ.get("LOCAL_LLM_MODEL", "qwen2.5:14b"))
    parser.add_argument("--llm-api-key", default=os.environ.get("LOCAL_LLM_API_KEY"))
    parser.add_argument("--target", default=None, help="Optional target slug (default: Swarm Broker)")
    parser.add_argument(
        "--track",
        choices=["cell_perturbation", "binder_design", "enzyme_redesign"],
        default="cell_perturbation",
        help="Target track for Swarm Broker selection (default: cell_perturbation)",
    )
    parser.add_argument("--wetlab-sprint", action="store_true", help="Prioritize active wet-lab targets")
    parser.add_argument("--recipe-id", default=os.environ.get("UNCRACKED_RECIPE_ID"))
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--results", default="results.tsv")
    parser.add_argument("--dry-run", action="store_true", help="Generate locally without submitting")
    parser.add_argument(
        "--allow-unfolded-sequence-draft",
        action="store_true",
        help="Allow text-only Track A sequence drafting for offline testing (not recommended for science)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("UNCRACKED_API_KEY")
    if not api_key:
        print(
            "ERROR: Export UNCRACKED_API_KEY first (get one at https://uncrackedcures.org).",
            file=sys.stderr,
        )
        return 1

    results_path = Path(args.results)
    for idx in range(max(1, args.cycles)):
        print(f"\n=== Cycle {idx + 1} / {args.cycles} ===", flush=True)
        run_cycle(
            api_base=args.api_base.rstrip("/"),
            api_key=api_key,
            llm_url=args.ollama_url,
            model=args.model,
            llm_api_key=args.llm_api_key,
            target_slug=args.target,
            wetlab_sprint=args.wetlab_sprint,
            recipe_id=args.recipe_id,
            results_path=results_path,
            dry_run=args.dry_run,
            track=args.track,
            allow_unfolded_sequence_draft=args.allow_unfolded_sequence_draft,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
