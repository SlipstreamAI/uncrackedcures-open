"""UncrackedCures Serverless Modal Cloud GPU Verifier (Boltz-2 MIT + CellGemma).

Cost-Safe Architecture (COST-1):
- Runs a lightweight, zero-GPU CPU preflight (`dispatch_tier1_queues`, 0.25 vCPU) every 5 minutes
  to check `peek_tier0_queue` over HTTPS ($0.00 GPU idle burn when queue is empty).
- Spawns `L40S` (Track A Boltz-2 + OpenMM) or `A10G` (Track B CellGemma) containers ONLY when
  claimable `tier0_screened` candidates actually exist, strictly capped at `max_containers=1`
  so concurrent GPU spend can never run away under burst traffic.

Deploy to Modal in 1 command:
    modal secret create uncrackedcures-verifier \
        VERIFIER_WORKER_SECRET=<your-secret> \
        UNCRACKED_BRIDGE_URL=https://uncrackedcures.org/api/v1/verifier/tier1
    modal deploy verifier/modal_app.py

License: Apache-2.0
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import urllib.request
from typing import Any


def _load_modal() -> Any | None:
    try:
        return importlib.import_module("modal")
    except ImportError:
        return None


def peek_claimable_queue_counts(bridge_url: str, secret: str) -> dict[str, int]:
    """Query zero-GPU claimable Tier 0 queue depth from the verifier bridge."""
    raw = json.dumps({"action": "peek_tier0_queue", "stale_minutes": 30}).encode("utf-8")
    req = urllib.request.Request(
        bridge_url,
        data=raw,
        method="POST",
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
            "User-Agent": "UncrackedCures-Modal-Preflight/2.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    counts = data.get("counts") or {}
    return {
        "binder_design": int(counts.get("binder_design") or 0),
        "enzyme_redesign": int(counts.get("enzyme_redesign") or 0),
        "cell_perturbation": int(counts.get("cell_perturbation") or 0),
        "total_claimable": int(counts.get("total_claimable") or 0),
    }


def _run_boltz2_batch_impl(weights_volume: Any, batch_size: int = 4) -> dict[str, Any]:
    sys.path.insert(0, "/app/verifier")
    from daemon import process_batch

    bridge_url = os.environ.get(
        "UNCRACKED_BRIDGE_URL",
        "https://uncrackedcures.org/api/v1/verifier/tier1",
    )
    secret = os.environ["VERIFIER_WORKER_SECRET"]
    signing_key = os.environ.get("VERIFIER_SIGNING_PRIVATE_KEY_HEX")
    total = 0
    for track_name in ("binder_design", "enzyme_redesign"):
        total += process_batch(
            bridge_url=bridge_url,
            secret=secret,
            worker_label="modal-l40s-boltz2",
            batch_size=batch_size,
            track=track_name,
            accelerator="gpu",
            cache_dir="/weights/boltz2",
            signing_private_key_hex=signing_key,
        )
    if total > 0:
        weights_volume.commit()
    return {"ok": True, "worker": "modal-l40s-boltz2", "processed": total}


def _run_cellgemma_batch_impl(weights_volume: Any, batch_size: int = 4) -> dict[str, Any]:
    sys.path.insert(0, "/app/verifier")
    os.environ["HF_HOME"] = "/weights/hf"
    from daemon import process_batch

    bridge_url = os.environ.get(
        "UNCRACKED_BRIDGE_URL",
        "https://uncrackedcures.org/api/v1/verifier/tier1",
    )
    secret = os.environ["VERIFIER_WORKER_SECRET"]
    signing_key = os.environ.get("VERIFIER_SIGNING_PRIVATE_KEY_HEX")
    total = process_batch(
        bridge_url=bridge_url,
        secret=secret,
        worker_label="modal-a10g-cellgemma",
        batch_size=batch_size,
        track="cell_perturbation",
        accelerator="gpu",
        load_in_4bit=False,
        signing_private_key_hex=signing_key,
    )
    if total > 0:
        weights_volume.commit()
    return {"ok": True, "worker": "modal-a10g-cellgemma", "processed": total}


_modal: Any | None = _load_modal()
app: Any = None
run_boltz2_track_a_batch: Any = None
run_cellgemma_track_b_batch: Any = None
dispatch_tier1_queues: Any = None

if _modal is not None:
    app = _modal.App("uncrackedcures-tier1-verifier")
    _weights_volume = _modal.Volume.from_name(
        "uncrackedcures-model-weights",
        create_if_missing=True,
    )

    _preflight_image = _modal.Image.debian_slim(python_version="3.11")

    _boltz_image = (
        _modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "wget", "ca-certificates")
        .pip_install("boltz>=2.1.0", "openmm>=8.1.0", "pdbfixer>=1.10", "pydantic>=2.10.0")
        .add_local_dir(".", remote_path="/app/verifier")
    )

    _cellgemma_image = (
        _modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.4.0",
            "transformers>=4.49.0",
            "accelerate>=1.3.0",
            "huggingface_hub>=0.28.0",
            "safetensors>=0.4.5",
            "pydantic>=2.10.0",
        )
        .add_local_dir(".", remote_path="/app/verifier")
    )

    def _boltz_entrypoint(batch_size: int = 4) -> dict[str, Any]:
        return _run_boltz2_batch_impl(_weights_volume, batch_size=batch_size)

    def _cellgemma_entrypoint(batch_size: int = 4) -> dict[str, Any]:
        return _run_cellgemma_batch_impl(_weights_volume, batch_size=batch_size)

    run_boltz2_track_a_batch = app.function(
        image=_boltz_image,
        gpu="L40S",
        timeout=1800,
        max_containers=1,
        volumes={"/weights": _weights_volume},
        secrets=[_modal.Secret.from_name("uncrackedcures-verifier")],
    )(_boltz_entrypoint)

    run_cellgemma_track_b_batch = app.function(
        image=_cellgemma_image,
        gpu="A10G",
        timeout=1200,
        max_containers=1,
        volumes={"/weights": _weights_volume},
        secrets=[_modal.Secret.from_name("uncrackedcures-verifier")],
    )(_cellgemma_entrypoint)

    def _dispatch_entrypoint() -> dict[str, Any]:
        bridge_url = os.environ.get(
            "UNCRACKED_BRIDGE_URL",
            "https://uncrackedcures.org/api/v1/verifier/tier1",
        )
        secret = os.environ["VERIFIER_WORKER_SECRET"]
        counts = peek_claimable_queue_counts(bridge_url, secret)
        spawned: list[str] = []

        if (counts["binder_design"] + counts["enzyme_redesign"]) > 0:
            run_boltz2_track_a_batch.spawn(batch_size=4)
            spawned.append("L40S:boltz2")
        if counts["cell_perturbation"] > 0:
            run_cellgemma_track_b_batch.spawn(batch_size=4)
            spawned.append("A10G:cellgemma")

        return {"ok": True, "counts": counts, "spawned": spawned}

    dispatch_tier1_queues = app.function(
        image=_preflight_image,
        cpu=0.25,
        memory=256,
        timeout=60,
        max_containers=1,
        secrets=[_modal.Secret.from_name("uncrackedcures-verifier")],
        schedule=_modal.Period(minutes=5),
    )(_dispatch_entrypoint)
