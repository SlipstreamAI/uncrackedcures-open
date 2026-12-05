"""UncrackedCures Serverless Modal Cloud GPU Verifier (Boltz-2 MIT + CellGemma).

Deploy to Modal in 1 command:
    modal secret create uncrackedcures-verifier \
        VERIFIER_WORKER_SECRET=<your-secret> \
        UNCRACKED_BRIDGE_URL=https://uncrackedcures.vercel.app/api/v1/verifier/tier1
    modal deploy verifier/modal_app.py

Runs every 5 minutes on an L40S / A10G GPU only when `tier0_screened` candidates
are queued, caching Boltz-2 and CellGemma model weights on a persistent Modal Volume.

License: Apache-2.0
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any


def _load_modal() -> Any | None:
    try:
        return importlib.import_module("modal")
    except ImportError:
        return None


def _run_boltz2_batch_impl(weights_volume: Any, batch_size: int = 4) -> dict[str, Any]:
    sys.path.insert(0, "/app/verifier")
    from daemon import process_batch

    bridge_url = os.environ.get(
        "UNCRACKED_BRIDGE_URL",
        "https://uncrackedcures.vercel.app/api/v1/verifier/tier1",
    )
    secret = os.environ["VERIFIER_WORKER_SECRET"]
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
        )
    weights_volume.commit()
    return {"ok": True, "worker": "modal-l40s-boltz2", "processed": total}


def _run_cellgemma_batch_impl(weights_volume: Any, batch_size: int = 4) -> dict[str, Any]:
    sys.path.insert(0, "/app/verifier")
    os.environ["HF_HOME"] = "/weights/hf"
    from daemon import process_batch

    bridge_url = os.environ.get(
        "UNCRACKED_BRIDGE_URL",
        "https://uncrackedcures.vercel.app/api/v1/verifier/tier1",
    )
    secret = os.environ["VERIFIER_WORKER_SECRET"]
    total = process_batch(
        bridge_url=bridge_url,
        secret=secret,
        worker_label="modal-a10g-cellgemma",
        batch_size=batch_size,
        track="cell_perturbation",
        accelerator="gpu",
        load_in_4bit=False,
    )
    weights_volume.commit()
    return {"ok": True, "worker": "modal-a10g-cellgemma", "processed": total}


_modal: Any | None = _load_modal()
app: Any = None
run_boltz2_track_a_batch: Any = None
run_cellgemma_track_b_batch: Any = None

if _modal is not None:
    app = _modal.App("uncrackedcures-tier1-verifier")
    _weights_volume = _modal.Volume.from_name(
        "uncrackedcures-model-weights",
        create_if_missing=True,
    )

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
        volumes={"/weights": _weights_volume},
        secrets=[_modal.Secret.from_name("uncrackedcures-verifier")],
        schedule=_modal.Period(minutes=5),
    )(_boltz_entrypoint)

    run_cellgemma_track_b_batch = app.function(
        image=_cellgemma_image,
        gpu="A10G",
        timeout=1200,
        volumes={"/weights": _weights_volume},
        secrets=[_modal.Secret.from_name("uncrackedcures-verifier")],
        schedule=_modal.Period(minutes=10),
    )(_cellgemma_entrypoint)
