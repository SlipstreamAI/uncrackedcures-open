"""UncrackedCures Tier 1 GPU Verifier Worker Daemon (Local NVIDIA GPU or Cloud Node).

Pulls `tier0_screened` candidates atomically via `/api/v1/verifier/tier1`
(or directly from Supabase Edge Function `gpu-verifier-bridge`), runs real
Boltz-2 (Track A) or `google/cellgemma-e4b` (Track B) physics verification,
uploads real docked 3D `.cif` structures to Supabase Storage `structures`,
and posts signed Tier 1 verdicts with artifact SHA-256 digests.

Example (Local RTX 5060 Ti / 4090 / A10G):
    export UNCRACKED_BRIDGE_URL="https://uncrackedcures.org/api/v1/verifier/tier1"
    export VERIFIER_WORKER_SECRET="<secret>"
    uv run python daemon.py --once --track binder_design --worker-label rtx5060ti-local

License: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from boltz2_backend import Boltz2Config, VerifierDependencyError
from cellgemma_backend import CellGemmaConfig
from signing import sign_manifest
from tier1b_crosscheck import is_openmm_available, run_openmm_complex_relaxation
from tier1c_developability import evaluate_tier1c_developability
from worker import (
    Modality,
    PerturbationItem,
    TargetSpec,
    TrackAPayload,
    TrackBPayload,
    TrackName,
    build_default_router,
)


def _post_bridge(bridge_url: str, secret: str, body: dict[str, Any]) -> dict[str, Any]:
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        bridge_url,
        data=raw,
        method="POST",
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
            "User-Agent": "UncrackedCures-GPU-Verifier/2.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Bridge HTTP {exc.code}: {err_body}") from exc


def _job_to_target_and_payload(
    job: dict[str, Any],
) -> tuple[TargetSpec, TrackAPayload | TrackBPayload]:
    track = str(job["target_track"])
    if track not in ("binder_design", "enzyme_redesign", "cell_perturbation"):
        raise ValueError(f"Unsupported track: {track!r}")
    typed_track: TrackName = track  # type: ignore[assignment]

    ref = job.get("reference_metadata") or {}
    constraints = job.get("constraints") or {}
    target = TargetSpec(
        id=str(job["target_id"]),
        slug=str(job["target_slug"]),
        name=str(job["target_name"]),
        track=typed_track,
        pdb_id=str(job["pdb_id"]) if job.get("pdb_id") else None,
        target_chains=str(job["target_chains"]) if job.get("target_chains") else None,
        trim_range=str(ref["trim_range"]) if ref.get("trim_range") else None,
        model_reference=str(ref["model_reference"]) if ref.get("model_reference") else None,
        cell_line=str(ref["cell_line"]) if ref.get("cell_line") else None,
        baseline_state=str(ref["baseline_state"]) if ref.get("baseline_state") else None,
        desired_phenotype=str(ref["desired_phenotype"]) if ref.get("desired_phenotype") else None,
        min_ipsae_threshold=(
            float(constraints["min_ipsae_threshold"])
            if constraints.get("min_ipsae_threshold") is not None
            else None
        ),
        min_plddt_threshold=float(constraints.get("min_plddt_threshold", 0.80)),
        min_phenotype_shift=(
            float(constraints["min_phenotype_shift"])
            if constraints.get("min_phenotype_shift") is not None
            else None
        ),
        min_viability_score=(
            float(constraints["min_viability_score"])
            if constraints.get("min_viability_score") is not None
            else None
        ),
        max_dosage_um=(
            float(constraints["max_dosage_um"])
            if constraints.get("max_dosage_um") is not None
            else None
        ),
        max_combination_size=(
            int(constraints["max_combination_size"])
            if constraints.get("max_combination_size") is not None
            else None
        ),
    )

    raw_payload = job.get("payload") or {}
    if typed_track == "cell_perturbation":
        items: list[PerturbationItem] = []
        for entry in raw_payload.get("perturbations", []):
            mod_str = str(entry["modality"])
            if mod_str not in ("small_molecule", "cytokine", "crispr_edit"):
                raise ValueError(f"Invalid Track B modality: {mod_str!r}")
            mod: Modality = mod_str  # type: ignore[assignment]
            items.append(
                PerturbationItem(
                    modality=mod,
                    identifier=str(entry["identifier"]),
                    dosage_um=(
                        float(entry["dosage_um"]) if entry.get("dosage_um") is not None else None
                    ),
                )
            )
        return target, TrackBPayload(perturbations=tuple(items))

    return target, TrackAPayload(sequence=str(raw_payload["sequence"]))


def process_batch(
    bridge_url: str,
    secret: str,
    worker_label: str,
    batch_size: int = 3,
    track: str | None = None,
    worker_contributor_id: str | None = None,
    accelerator: str = "gpu",
    load_in_4bit: bool = False,
    cache_dir: str | None = None,
    signing_private_key_hex: str | None = None,
    enable_openmm_tier1b: bool = True,
    enable_tier1c_developability: bool = True,
) -> int:
    """Claim and process one batch of Tier 0 screened submissions on real GPU physics."""
    claim_body: dict[str, Any] = {
        "action": "claim_tier0_batch",
        "limit": batch_size,
        "worker_label": worker_label,
    }
    if track is not None and track != "":
        claim_body["track"] = track

    claimed = _post_bridge(bridge_url, secret, claim_body)
    jobs = claimed.get("jobs", [])
    if not jobs:
        return 0

    router = build_default_router(
        boltz_config=Boltz2Config(accelerator=accelerator, cache_dir=cache_dir),
        cellgemma_config=CellGemmaConfig(load_in_4bit=load_in_4bit),
    )

    processed = 0
    for job in jobs:
        sub_id = str(job["submission_id"])
        slug = str(job["target_slug"])
        print(f"[tier1-gpu] Verifying {sub_id} ({slug} / {job['target_track']})...", flush=True)

        try:
            target, payload = _job_to_target_and_payload(job)
            outcome = router.verify(target, payload)

            structure_url: str | None = None
            artifact_sha = outcome.artifact_sha256
            if outcome.structure_cif_content is not None and outcome.structure_cif_content != "":
                up = _post_bridge(
                    bridge_url,
                    secret,
                    {
                        "action": "upload_structure",
                        "submission_id": sub_id,
                        "target_slug": slug,
                        "format": "cif",
                        "content": outcome.structure_cif_content,
                    },
                )
                structure_url = str(up.get("structure_cif_url") or "") or None
                artifact_sha = str(up.get("artifact_sha256") or artifact_sha or "") or None

            verdict_str = "pass" if outcome.status == "verified" else "fail"
            verifier_version = outcome.metrics.model_reference or "boltz2-mit-tier1-v1"
            metrics_dict: dict[str, Any] = dict(outcome.metrics.to_dict())
            failure_tags_list = list(outcome.failure_tags) if outcome.failure_tags else []
            failure_summary = outcome.failure_summary

            # Orthogonal Tier 1B OpenMM Amber14+GBn2 molecular-mechanics stability cross-check
            if (
                enable_openmm_tier1b
                and outcome.status == "verified"
                and outcome.structure_cif_content is not None
                and outcome.structure_cif_content != ""
                and is_openmm_available()
            ):
                print(f"[tier1b-openmm] Running Amber14+GBn2 relaxation on {sub_id}...", flush=True)
                omm = run_openmm_complex_relaxation(outcome.structure_cif_content)
                metrics_dict["openmm_energy_kcal_mol"] = omm.relaxed_energy_kcal_mol
                metrics_dict["openmm_ca_rmsd"] = omm.ca_rmsd_angstrom
                metrics_dict["openmm_clashes"] = omm.severe_clash_count
                metrics_dict["openmm_passed"] = omm.passed
                metrics_dict["tier1b_engine"] = f"openmm-amber14-gbn2 ({omm.platform_name})"
                if omm.passed:
                    metrics_dict["calibration_status"] = "tier1a_plus_tier1b_openmm"
                else:
                    verdict_str = "fail"
                    failure_tags_list.append("openmm_instability")
                    failure_summary = (
                        f"Tier 1B OpenMM Amber14+GBn2 rejected structure "
                        f"(E={omm.relaxed_energy_kcal_mol:.1f} kcal/mol, "
                        f"RMSD={omm.ca_rmsd_angstrom:.2f} A, clashes={omm.severe_clash_count})"
                    )

            # Tier 1C in-silico developability & immunogenicity triage heuristics
            if isinstance(payload, TrackAPayload):
                if enable_tier1c_developability and verdict_str == "pass":
                    tier1c = metrics_dict.get("tier1c_developability")
                    if not isinstance(tier1c, dict):
                        tier1c = evaluate_tier1c_developability(payload.sequence)
                        metrics_dict["tier1c_developability"] = tier1c
                    print(
                        f"[tier1c-developability] {sub_id} "
                        f"score={tier1c['developability_score']:.4f} "
                        f"pass={tier1c['developability_pass']} "
                        f"flags={tier1c['developability_flags']}",
                        flush=True,
                    )
                else:
                    metrics_dict.pop("tier1c_developability", None)

            manifest: dict[str, Any] = {
                "submission_id": sub_id,
                "target_slug": slug,
                "verdict": verdict_str,
                "composite_score": outcome.composite_score,
                "metrics": metrics_dict,
                "artifact_sha256": artifact_sha,
                "model_weights_sha256": outcome.model_weights_sha256,
                "verifier_version": verifier_version,
            }
            sig_hex = (
                sign_manifest(signing_private_key_hex, manifest)
                if signing_private_key_hex is not None and signing_private_key_hex.strip() != ""
                else None
            )

            verdict_res = _post_bridge(
                bridge_url,
                secret,
                {
                    "action": "submit_tier1_verdict",
                    "submission_id": sub_id,
                    "verdict": verdict_str,
                    "metrics": metrics_dict,
                    "composite_score": outcome.composite_score,
                    "failure_tags": failure_tags_list or None,
                    "failure_summary": failure_summary,
                    "verifier_version": verifier_version,
                    "worker_label": worker_label,
                    "worker_contributor_id": worker_contributor_id,
                    "structure_cif_url": structure_url,
                    "artifact_sha256": artifact_sha,
                    "model_weights_sha256": outcome.model_weights_sha256,
                    "manifest_json": manifest,
                    "manifest_signature_hex": sig_hex,
                },
            )
            has_cif = "yes" if structure_url is not None else "no"
            sig_ok = bool(verdict_res.get("signature_verified"))
            print(
                f"[tier1-gpu] Completed {sub_id} -> {outcome.status.upper()} "
                f"(score={outcome.composite_score:.4f}, cif={has_cif}, ed25519_verified={sig_ok}) "
                f"bridge_ok={bool((verdict_res.get('result') or {}).get('ok'))}",
                flush=True,
            )
            processed += 1
        except VerifierDependencyError:
            raise
        except Exception as job_err:
            err_msg = f"{type(job_err).__name__}: {job_err}"[:480]
            print(
                f"[tier1-gpu] Job {sub_id} ({slug}) failed ({err_msg}); "
                "reporting attempt to dead-letter breaker.",
                file=sys.stderr,
                flush=True,
            )
            try:
                _post_bridge(
                    bridge_url,
                    secret,
                    {
                        "action": "report_worker_error",
                        "submission_id": sub_id,
                        "error_summary": err_msg,
                    },
                )
            except Exception as report_err:
                print(
                    f"[tier1-gpu] Could not report worker error for {sub_id}: {report_err}",
                    file=sys.stderr,
                )

    return processed


def main() -> int:
    parser = argparse.ArgumentParser(description="UncrackedCures Tier 1 GPU Verifier Worker")
    parser.add_argument(
        "--bridge-url",
        default=os.environ.get(
            "UNCRACKED_BRIDGE_URL",
            "https://uncrackedcures.org/api/v1/verifier/tier1",
        ),
        help="Tier 1 GPU Verifier Bridge URL",
    )
    parser.add_argument(
        "--worker-label",
        default=os.environ.get("UNCRACKED_WORKER_LABEL", f"gpu-{socket.gethostname()}"),
        help="Worker label recorded on verifier_attestations",
    )
    parser.add_argument(
        "--worker-contributor-id",
        default=os.environ.get("UNCRACKED_WORKER_CONTRIBUTOR_ID"),
        help="Optional contributor UUID to earn +5 Peer Verifier Credits per external validation",
    )
    parser.add_argument(
        "--track",
        choices=["binder_design", "enzyme_redesign", "cell_perturbation"],
        default=None,
        help="Optional track filter (e.g. binder_design for Boltz-2-only workers)",
    )
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--accelerator", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 for 16GB GPUs")
    parser.add_argument("--cache-dir", default=os.environ.get("BOLTZ_CACHE"))
    parser.add_argument("--once", action="store_true", help="Process one batch and exit")
    parser.add_argument("--interval", type=int, default=30, help="Poll interval seconds")
    args = parser.parse_args()

    secret = os.environ.get("VERIFIER_WORKER_SECRET")
    if secret is None or secret.strip() == "":
        print(
            "ERROR: Set scoped VERIFIER_WORKER_SECRET (uc_worker_...) in environment.",
            file=sys.stderr,
        )
        return 1
    signing_key = os.environ.get("VERIFIER_SIGNING_PRIVATE_KEY_HEX")

    while True:
        try:
            count = process_batch(
                bridge_url=args.bridge_url,
                secret=secret,
                worker_label=args.worker_label,
                batch_size=args.batch_size,
                track=args.track,
                worker_contributor_id=args.worker_contributor_id,
                accelerator=args.accelerator,
                load_in_4bit=args.load_in_4bit,
                cache_dir=args.cache_dir,
                signing_private_key_hex=signing_key,
            )
            if count == 0:
                print("[tier1-gpu] Queue empty (0 tier0_screened candidates waiting).", flush=True)
        except VerifierDependencyError as dep_err:
            print(f"[tier1-gpu] DEPENDENCY ERROR: {dep_err}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"[tier1-gpu] Worker cycle error: {exc}", file=sys.stderr)

        if args.once:
            return 0
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
