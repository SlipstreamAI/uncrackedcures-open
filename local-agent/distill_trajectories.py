#!/usr/bin/env python3
"""UncrackedCures Open Trajectory Dataset Exporter (SFT & DPO JSONL).

Strictly read-only CLI and library that consumes public UncrackedCures REST
endpoints (GET only, zero authentication required, zero telemetry/tracking) or
offline JSON fixture files and exports cleared, verified scientific trajectories
for local fine-tuning (QLoRA SFT and DPO/preference optimization):

  - Reads public targets, submissions, graveyard records, and program.md briefs
  - Strictly excludes non-cleared or biosecurity-flagged/pending/rejected records
  - Emits SFT (`prompt` / `completion`) JSONL records for verified Tier 1/2 winners
    plus parent-chain refinement examples
  - Emits DPO (`prompt` / `chosen` / `rejected`) JSONL pairs from:
      1. `parent_submission_id` improvement & graveyard-rescue chains
      2. Verified Tier 1/2 winners paired against cleared same-target graveyard runs
  - Writes a deterministic `manifest.json` with counts and SHA-256 checksums

Dependencies: Python standard library only.
License: Apache-2.0 | Exported public scientific records: CC BY-SA 4.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_API_BASE = "https://uncrackedcures.org"
DATASET_SCHEMA_VERSION = "uncrackedcures.trajectory.v1"
DATA_LICENSE = "CC BY-SA 4.0"

CLEARED_BIOSECURITY_VALUES = frozenset({"pass", "cleared"})
CLEARED_REVIEW_VALUES = frozenset({"cleared", "pass"})
VALIDATED_WINNER_TIERS = frozenset({"tier1_validated", "tier2_wetlab_hit"})
GRAVEYARD_TIERS = frozenset({"graveyard", "tier2_wetlab_miss"})
NON_CLEARED_STATUSES = frozenset({"queued", "pending", "flagged", "rejected", "blocked"})
PUBLIC_CLEARED_STATUSES = frozenset({"verified", "wetlab_hit", "wetlab_dispatched", "graveyard"})
BIOSECURITY_TAG_TOKENS = (
    "biosecurity",
    "dual_use",
    "select_agent",
    "toxin",
    "pathogen",
    "blocked_sequence",
)

UNTRUSTED_BLACKBOARD_HTML_RE = re.compile(
    r"<!--\s*BEGIN_UNTRUSTED_BLACKBOARD_DATA\s*-->[\s\S]*?(?:<!--\s*END_UNTRUSTED_BLACKBOARD_DATA\s*-->|$)",
    re.IGNORECASE,
)
UNTRUSTED_BLACKBOARD_LINE_RE = re.compile(
    r"^[ \t]*BEGIN_UNTRUSTED_BLACKBOARD_DATA[ \t]*$[\s\S]*?(?:^[ \t]*END_UNTRUSTED_BLACKBOARD_DATA[ \t]*$|$)",
    re.IGNORECASE | re.MULTILINE,
)


def strip_untrusted_blackboard_blocks(program_md: str) -> str:
    """Strip untrusted contributor blackboard data blocks from program.md before distillation."""
    if not program_md:
        return ""
    cleaned = UNTRUSTED_BLACKBOARD_HTML_RE.sub("", program_md)
    cleaned = UNTRUSTED_BLACKBOARD_LINE_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@dataclass
class ExportStats:
    targets_scanned: int = 0
    records_inspected: int = 0
    records_excluded_clearance: int = 0
    records_excluded_invalid: int = 0
    winners_eligible: int = 0
    graveyard_eligible: int = 0
    sft_standard_count: int = 0
    sft_refinement_count: int = 0
    dpo_parent_chain_count: int = 0
    dpo_same_target_graveyard_count: int = 0
    per_target: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets_scanned": self.targets_scanned,
            "records_inspected": self.records_inspected,
            "records_excluded_clearance": self.records_excluded_clearance,
            "records_excluded_invalid": self.records_excluded_invalid,
            "winners_eligible": self.winners_eligible,
            "graveyard_eligible": self.graveyard_eligible,
            "sft_total": self.sft_standard_count + self.sft_refinement_count,
            "sft_standard": self.sft_standard_count,
            "sft_parent_refinement": self.sft_refinement_count,
            "dpo_total": self.dpo_parent_chain_count + self.dpo_same_target_graveyard_count,
            "dpo_parent_chain": self.dpo_parent_chain_count,
            "dpo_same_target_graveyard": self.dpo_same_target_graveyard_count,
            "per_target": self.per_target,
        }


def http_get_json(url: str, timeout: int = 45) -> dict[str, Any]:
    """Strictly read-only HTTP GET returning parsed JSON (no telemetry, no mutations)."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "UncrackedCures-Trajectory-Distiller/1.0",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} GET {url}: {err_text[:300]}") from exc


def http_get_text(url: str, timeout: int = 30) -> str:
    """Strictly read-only HTTP GET returning UTF-8 text."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "UncrackedCures-Trajectory-Distiller/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} GET {url}: {err_text[:300]}") from exc


def _norm_str(value: Any) -> str:
    return str(value).strip().lower() if value is not None else ""


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def resolve_verification_tier(record: dict[str, Any]) -> str:
    """Resolve canonical verification tier matching src/lib/science/benchmarks.ts."""
    tier = _norm_str(record.get("verification_tier"))
    if tier:
        return tier
    status = _norm_str(record.get("status"))
    if status == "wetlab_hit":
        return "tier2_wetlab_hit"
    if status == "graveyard":
        return "graveyard"
    if status == "verified":
        return "tier0_screened"
    return "pending"


def is_record_cleared(
    record: dict[str, Any],
    *,
    require_explicit_clearance: bool = False,
) -> bool:
    """Return True iff the submission is cleared for open dataset export.

    Rules:
      1. Any biosecurity-related failure tag -> EXCLUDE.
      2. If `biosecurity_review_status` is present, it must be `"cleared"` (or `"pass"`).
      3. If `biosecurity_status` key is present, its value must be `"pass"` or `"cleared"`.
         An explicit `None`, `"pending"`, `"flagged"`, or `"rejected"` -> EXCLUDE.
      4. Pending/queued/flagged/rejected/blocked statuses or `pending` tier -> EXCLUDE.
      5. If neither biosecurity field is present (e.g. compact public REST summary):
         - Excluded when `require_explicit_clearance=True`.
         - Allowed when `require_explicit_clearance=False` only if the record is in a
           cleared public terminal/validated state (`status` in PUBLIC_CLEARED_STATUSES
           or resolved tier in VALIDATED_WINNER_TIERS | GRAVEYARD_TIERS).
    """
    if not isinstance(record, dict):
        return False

    failure_tags = record.get("failure_tags") or []
    if isinstance(failure_tags, list):
        for tag in failure_tags:
            tag_norm = _norm_str(tag)
            if any(token in tag_norm for token in BIOSECURITY_TAG_TOKENS):
                return False

    has_review_key = "biosecurity_review_status" in record
    if has_review_key:
        review_val = _norm_str(record.get("biosecurity_review_status"))
        if review_val not in CLEARED_REVIEW_VALUES:
            return False

    has_bio_key = "biosecurity_status" in record
    if has_bio_key:
        bio_val = _norm_str(record.get("biosecurity_status"))
        if bio_val not in CLEARED_BIOSECURITY_VALUES:
            return False

    status = _norm_str(record.get("status"))
    if status in NON_CLEARED_STATUSES:
        return False

    tier = resolve_verification_tier(record)
    if tier == "pending":
        return False

    if require_explicit_clearance and not (has_bio_key or has_review_key):
        return False

    if has_bio_key or has_review_key:
        return True

    return status in PUBLIC_CLEARED_STATUSES or tier in (
        VALIDATED_WINNER_TIERS | GRAVEYARD_TIERS
    )


def is_validated_winner(record: dict[str, Any]) -> bool:
    """Return True for Tier 1 validated or Tier 2 wet-lab hit records."""
    return resolve_verification_tier(record) in VALIDATED_WINNER_TIERS


def is_graveyard_failure(record: dict[str, Any]) -> bool:
    """Return True for graveyard or Tier 2 wet-lab miss records."""
    tier = resolve_verification_tier(record)
    status = _norm_str(record.get("status"))
    return tier in GRAVEYARD_TIERS or status == "graveyard"


def has_exportable_payload(record: dict[str, Any]) -> bool:
    payload = record.get("payload")
    if not isinstance(payload, dict) or not payload:
        return False
    if "sequence" in payload:
        seq = payload.get("sequence")
        return isinstance(seq, str) and len(seq.strip()) > 0
    if "perturbations" in payload:
        perts = payload.get("perturbations")
        return isinstance(perts, list) and len(perts) > 0
    return True


def format_candidate_completion(record: dict[str, Any]) -> str:
    """Serialize a submission payload into a deterministic JSON completion string."""
    payload = record.get("payload") or {}
    obj: dict[str, Any] = {}
    if "sequence" in payload:
        obj["sequence"] = str(payload["sequence"]).strip().upper()
    elif "perturbations" in payload:
        obj["perturbations"] = payload["perturbations"]
    else:
        obj.update(payload)

    design_method = record.get("design_method")
    if design_method:
        obj["design_method"] = str(design_method).strip()
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def build_target_prompt(
    target: dict[str, Any],
    program_md: str = "",
    *,
    max_program_chars: int = 2400,
) -> str:
    """Build a deterministic, leak-free target prompt shared by SFT and DPO pairs."""
    slug = str(target.get("slug") or "unknown-target")
    name = str(target.get("name") or slug)
    track = str(target.get("track") or "binder_design")
    disease_area = str(target.get("disease_area") or "").strip()
    constraints = target.get("constraints") or {}

    header_lines = [
        f"Target: {name} ({slug})",
        f"Track: {track}",
    ]
    if disease_area:
        header_lines.append(f"Disease Area: {disease_area}")
    if target.get("pdb_id"):
        header_lines.append(f"PDB ID: {target['pdb_id']}")
    if constraints:
        header_lines.append(
            f"Constraints: {json.dumps(constraints, sort_keys=True, ensure_ascii=False)}"
        )

    brief = strip_untrusted_blackboard_blocks(program_md)[:max_program_chars] if program_md else ""
    parts = ["\n".join(header_lines)]
    if brief:
        parts.append(f"Program Brief:\n{brief}")

    if track == "cell_perturbation":
        parts.append(
            "Task: Propose a safe, constraint-compliant drug-repurposing perturbation "
            'candidate as a single JSON object with key "perturbations".'
        )
    else:
        parts.append(
            "Task: Propose a novel, soluble, constraint-compliant amino acid sequence "
            'candidate as a single JSON object with key "sequence".'
        )
    return "\n\n".join(parts)


def build_refinement_prompt(
    base_prompt: str,
    parent: dict[str, Any],
) -> str:
    """Build a parent-chain refinement SFT prompt showing what failed or scored lower."""
    parent_completion = format_candidate_completion(parent)
    tags = parent.get("failure_tags") or []
    summary = str(parent.get("failure_summary") or "").strip()
    parent_score = _as_float(parent.get("composite_score"))

    feedback_lines = [f"Previous Candidate:\n{parent_completion}"]
    if tags:
        feedback_lines.append(f"Failure Tags: {', '.join(str(t) for t in tags)}")
    if summary:
        feedback_lines.append(f"Failure Summary: {summary}")
    if parent_score is not None:
        feedback_lines.append(f"Previous Composite Score: {parent_score:.4f}")
    feedback_lines.append(
        "Revise the candidate to resolve the failure modes and improve verified score."
    )
    return f"{base_prompt}\n\n" + "\n".join(feedback_lines)


def _merge_target_records(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect and deduplicate all submission records for a target bundle."""
    by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []

    def ingest(entries: Any, *, default_status: str | None = None, default_tier: str | None = None) -> None:
        if not isinstance(entries, list):
            return
        for raw in entries:
            if not isinstance(raw, dict):
                continue
            rec = dict(raw)
            if default_status and not rec.get("status"):
                rec["status"] = default_status
            if default_tier and not rec.get("verification_tier"):
                rec["verification_tier"] = default_tier
            rec_id = str(rec.get("id") or "").strip()
            if not rec_id:
                continue
            if rec_id in by_id:
                merged = dict(by_id[rec_id])
                for key, val in rec.items():
                    if val is not None and (key not in merged or merged[key] is None):
                        merged[key] = val
                by_id[rec_id] = merged
            else:
                by_id[rec_id] = rec
                ordered_ids.append(rec_id)

    ingest(bundle.get("submissions"))
    ingest(bundle.get("leaderboard"))
    ingest(bundle.get("screened"))
    ingest(bundle.get("graveyard"), default_status="graveyard", default_tier="graveyard")

    return [by_id[rid] for rid in ordered_ids]


def extract_trajectories_from_bundles(
    bundles: list[dict[str, Any]],
    *,
    require_explicit_clearance: bool = False,
    max_pairs_per_winner: int = 5,
    min_score_margin: float = 0.02,
    include_refinement_sft: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], ExportStats]:
    """Extract cleared SFT and DPO records from normalized target bundles.

    Each bundle has shape:
        {
            "target": {slug, name, track, constraints, ...},
            "program_md": "...",
            "submissions": [...],   # or leaderboard/screened/graveyard
            "leaderboard": [...],
            "screened": [...],
            "graveyard": [...],
        }
    """
    stats = ExportStats()
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    for bundle in bundles:
        target = bundle.get("target") or {
            k: v
            for k, v in bundle.items()
            if k not in {"submissions", "leaderboard", "screened", "graveyard", "program_md"}
        }
        slug = str(target.get("slug") or "unknown-target")
        track = str(target.get("track") or "binder_design")
        program_md = str(bundle.get("program_md") or "")

        stats.targets_scanned += 1
        target_counter = {
            "inspected": 0,
            "excluded_clearance": 0,
            "winners": 0,
            "graveyard": 0,
            "sft": 0,
            "dpo_parent_chain": 0,
            "dpo_same_target_graveyard": 0,
        }

        all_records = _merge_target_records(bundle)
        cleared_by_id: dict[str, dict[str, Any]] = {}
        winners: list[dict[str, Any]] = []
        graveyard: list[dict[str, Any]] = []

        for rec in all_records:
            stats.records_inspected += 1
            target_counter["inspected"] += 1

            if not is_record_cleared(
                rec, require_explicit_clearance=require_explicit_clearance
            ):
                stats.records_excluded_clearance += 1
                target_counter["excluded_clearance"] += 1
                continue

            if not has_exportable_payload(rec):
                stats.records_excluded_invalid += 1
                continue

            rec_id = str(rec["id"])
            cleared_by_id[rec_id] = rec
            if is_validated_winner(rec):
                winners.append(rec)
            elif is_graveyard_failure(rec):
                graveyard.append(rec)

        # Deterministic ordering: Tier 2 wet-lab hits first, then highest composite_score, then id
        def winner_sort_key(r: dict[str, Any]) -> tuple[int, float, str]:
            tier_rank = 2 if resolve_verification_tier(r) == "tier2_wetlab_hit" else 1
            score = _as_float(r.get("composite_score"))
            return (-tier_rank, -(score if score is not None else -1.0), str(r["id"]))

        def graveyard_sort_key(r: dict[str, Any]) -> tuple[int, float, str]:
            has_tags = 1 if (r.get("failure_tags") or r.get("failure_summary")) else 0
            score = _as_float(r.get("composite_score"))
            return (-has_tags, score if score is not None else -1.0, str(r["id"]))

        winners.sort(key=winner_sort_key)
        graveyard.sort(key=graveyard_sort_key)

        stats.winners_eligible += len(winners)
        stats.graveyard_eligible += len(graveyard)
        target_counter["winners"] = len(winners)
        target_counter["graveyard"] = len(graveyard)

        if not winners:
            stats.per_target[slug] = target_counter
            continue

        base_prompt = build_target_prompt(target, program_md)
        emitted_dpo_pairs: set[tuple[str, str]] = set()

        for winner in winners:
            winner_id = str(winner["id"])
            winner_tier = resolve_verification_tier(winner)
            winner_score = _as_float(winner.get("composite_score"))
            winner_completion = format_candidate_completion(winner)
            parent_id = winner.get("parent_submission_id")
            parent_id_str = str(parent_id).strip() if parent_id else None

            # 1. Standard SFT record for verified Tier 1/2 winner
            sft_rows.append(
                {
                    "prompt": base_prompt,
                    "completion": winner_completion,
                    "metadata": {
                        "target_slug": slug,
                        "track": track,
                        "submission_id": winner_id,
                        "parent_submission_id": parent_id_str,
                        "verification_tier": winner_tier,
                        "composite_score": winner_score,
                        "pair_type": "verified_winner",
                        "license": DATA_LICENSE,
                    },
                }
            )
            stats.sft_standard_count += 1
            target_counter["sft"] += 1

            # 2. Parent-chain DPO pair & optional refinement SFT record
            if parent_id_str and parent_id_str != winner_id and parent_id_str in cleared_by_id:
                parent = cleared_by_id[parent_id_str]
                parent_completion = format_candidate_completion(parent)
                parent_is_failure = is_graveyard_failure(parent)
                parent_score = _as_float(parent.get("composite_score"))
                score_improved = (
                    winner_score is not None
                    and parent_score is not None
                    and (winner_score - parent_score) >= min_score_margin
                )
                if parent_completion != winner_completion and (
                    parent_is_failure or score_improved
                ):
                    pair_key = (winner_id, parent_id_str)
                    if pair_key not in emitted_dpo_pairs:
                        emitted_dpo_pairs.add(pair_key)
                        dpo_rows.append(
                            {
                                "prompt": base_prompt,
                                "chosen": winner_completion,
                                "rejected": parent_completion,
                                "metadata": {
                                    "target_slug": slug,
                                    "track": track,
                                    "chosen_id": winner_id,
                                    "rejected_id": parent_id_str,
                                    "pair_source": "parent_chain",
                                    "parent_was_graveyard": parent_is_failure,
                                    "chosen_tier": winner_tier,
                                    "rejected_tier": resolve_verification_tier(parent),
                                    "chosen_score": winner_score,
                                    "rejected_score": parent_score,
                                    "failure_tags": list(parent.get("failure_tags") or []),
                                    "license": DATA_LICENSE,
                                },
                            }
                        )
                        stats.dpo_parent_chain_count += 1
                        target_counter["dpo_parent_chain"] += 1

                    if include_refinement_sft:
                        sft_rows.append(
                            {
                                "prompt": build_refinement_prompt(base_prompt, parent),
                                "completion": winner_completion,
                                "metadata": {
                                    "target_slug": slug,
                                    "track": track,
                                    "submission_id": winner_id,
                                    "parent_submission_id": parent_id_str,
                                    "verification_tier": winner_tier,
                                    "composite_score": winner_score,
                                    "pair_type": "parent_chain_refinement",
                                    "license": DATA_LICENSE,
                                },
                            }
                        )
                        stats.sft_refinement_count += 1
                        target_counter["sft"] += 1

            # 3. Same-target graveyard DPO pairs (deduplicated against parent chains)
            paired_count = 0
            for failed in graveyard:
                if paired_count >= max_pairs_per_winner:
                    break
                failed_id = str(failed["id"])
                if failed_id == winner_id:
                    continue
                pair_key = (winner_id, failed_id)
                if pair_key in emitted_dpo_pairs:
                    continue
                failed_completion = format_candidate_completion(failed)
                if failed_completion == winner_completion:
                    continue
                emitted_dpo_pairs.add(pair_key)
                dpo_rows.append(
                    {
                        "prompt": base_prompt,
                        "chosen": winner_completion,
                        "rejected": failed_completion,
                        "metadata": {
                            "target_slug": slug,
                            "track": track,
                            "chosen_id": winner_id,
                            "rejected_id": failed_id,
                            "pair_source": "same_target_graveyard",
                            "chosen_tier": winner_tier,
                            "rejected_tier": resolve_verification_tier(failed),
                            "chosen_score": winner_score,
                            "rejected_score": _as_float(failed.get("composite_score")),
                            "failure_tags": list(failed.get("failure_tags") or []),
                            "license": DATA_LICENSE,
                        },
                    }
                )
                stats.dpo_same_target_graveyard_count += 1
                target_counter["dpo_same_target_graveyard"] += 1
                paired_count += 1

        stats.per_target[slug] = target_counter

    return sft_rows, dpo_rows, stats


def fetch_bundles_from_api(
    api_base: str,
    *,
    target_slugs: list[str] | None = None,
    track: str | None = None,
    tier: str | None = None,
    target_limit: int = 50,
    submissions_limit: int = 100,
    graveyard_limit: int = 200,
    fetch_program_md: bool = True,
) -> list[dict[str, Any]]:
    """Read-only fetch of public UncrackedCures targets, submissions, graveyard & program.md."""
    base = api_base.rstrip("/")
    params: dict[str, str] = {"limit": str(target_limit)}
    if track:
        params["track"] = track
    if tier:
        params["tier"] = tier
    qs = urllib.parse.urlencode(params)
    targets_resp = http_get_json(f"{base}/api/v1/targets?{qs}")
    targets = list(targets_resp.get("targets") or [])

    if target_slugs:
        wanted = {s.strip() for s in target_slugs if s.strip()}
        targets = [t for t in targets if str(t.get("slug")) in wanted]

    bundles: list[dict[str, Any]] = []
    for target in targets:
        slug = str(target.get("slug") or "").strip()
        if not slug:
            continue
        encoded_slug = urllib.parse.quote(slug, safe="")
        sub_resp = http_get_json(
            f"{base}/api/v1/targets/{encoded_slug}/submissions?limit={submissions_limit}"
        )
        graveyard_resp = http_get_json(
            f"{base}/api/v1/targets/{encoded_slug}/graveyard?limit={graveyard_limit}"
        )
        program_md = ""
        if fetch_program_md:
            try:
                program_md = http_get_text(f"{base}/targets/{encoded_slug}/program.md")
            except RuntimeError:
                program_md = ""

        merged_target = dict(target)
        if isinstance(sub_resp.get("target"), dict):
            merged_target.update(sub_resp["target"])

        combined_graveyard = list(sub_resp.get("graveyard") or []) + list(
            graveyard_resp.get("graveyard") or []
        )
        bundles.append(
            {
                "target": merged_target,
                "program_md": program_md,
                "leaderboard": list(sub_resp.get("leaderboard") or []),
                "screened": list(sub_resp.get("screened") or []),
                "graveyard": combined_graveyard,
            }
        )
    return bundles


def load_bundles_from_fixture(fixture_path: Path) -> list[dict[str, Any]]:
    """Load target bundles from a local JSON file or directory (zero network)."""
    if fixture_path.is_dir():
        bundles: list[dict[str, Any]] = []
        for path in sorted(fixture_path.glob("*.json")):
            bundles.extend(load_bundles_from_fixture(path))
        return bundles

    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("bundles"), list):
            return [item for item in data["bundles"] if isinstance(item, dict)]
        if isinstance(data.get("targets"), list):
            return [item for item in data["targets"] if isinstance(item, dict)]
        if "target" in data or "submissions" in data or "leaderboard" in data:
            return [data]
    raise ValueError(f"Unsupported fixture JSON structure in {fixture_path}")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            fh.write(line)
            digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def export_dataset(
    bundles: list[dict[str, Any]],
    out_dir: Path,
    *,
    source_mode: str,
    source_ref: str,
    require_explicit_clearance: bool = False,
    max_pairs_per_winner: int = 5,
    min_score_margin: float = 0.02,
    include_refinement_sft: bool = True,
) -> dict[str, Any]:
    """Export `sft.jsonl`, `dpo.jsonl`, and `manifest.json` into `out_dir`."""
    sft_rows, dpo_rows, stats = extract_trajectories_from_bundles(
        bundles,
        require_explicit_clearance=require_explicit_clearance,
        max_pairs_per_winner=max_pairs_per_winner,
        min_score_margin=min_score_margin,
        include_refinement_sft=include_refinement_sft,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    manifest_path = out_dir / "manifest.json"

    sft_sha256 = _write_jsonl(sft_path, sft_rows)
    dpo_sha256 = _write_jsonl(dpo_path, dpo_rows)

    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "license": DATA_LICENSE,
        "read_only": True,
        "telemetry": False,
        "source": {
            "mode": source_mode,
            "ref": source_ref,
        },
        "filters": {
            "biosecurity_policy": "cleared_only",
            "require_explicit_clearance": require_explicit_clearance,
            "winner_tiers": sorted(VALIDATED_WINNER_TIERS),
            "graveyard_tiers": sorted(GRAVEYARD_TIERS),
            "max_pairs_per_winner": max_pairs_per_winner,
            "min_score_margin": min_score_margin,
            "include_refinement_sft": include_refinement_sft,
        },
        "counts": stats.to_dict(),
        "files": {
            "sft_jsonl": {
                "filename": sft_path.name,
                "records": len(sft_rows),
                "sha256": sft_sha256,
            },
            "dpo_jsonl": {
                "filename": dpo_path.name,
                "records": len(dpo_rows),
                "sha256": dpo_sha256,
            },
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export cleared UncrackedCures Tier 1/2 trajectories and graveyard pairs "
            "to SFT and DPO JSONL datasets (read-only, stdlib-only)."
        )
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Offline local JSON fixture file or directory (zero network requests)",
    )
    source.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"Public UncrackedCures API base URL (default: {DEFAULT_API_BASE})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("distilled_dataset"),
        help="Output directory for sft.jsonl, dpo.jsonl, and manifest.json",
    )
    parser.add_argument(
        "--target",
        action="append",
        dest="targets",
        default=None,
        help="Filter to specific target slug(s); repeatable",
    )
    parser.add_argument(
        "--track",
        choices=["binder_design", "enzyme_redesign", "cell_perturbation"],
        default=None,
        help="Optional track filter when reading from the public API",
    )
    parser.add_argument(
        "--tier",
        choices=["benchmark", "rare", "immunology", "moonshot", "cross_domain"],
        default=None,
        help="Optional target tier filter when reading from the public API",
    )
    parser.add_argument(
        "--target-limit",
        type=int,
        default=50,
        help="Maximum targets to fetch from GET /api/v1/targets (default: 50)",
    )
    parser.add_argument(
        "--submissions-limit",
        type=int,
        default=100,
        help="Maximum submissions per target (default: 100)",
    )
    parser.add_argument(
        "--graveyard-limit",
        type=int,
        default=200,
        help="Maximum graveyard entries per target (default: 200)",
    )
    parser.add_argument(
        "--max-pairs-per-winner",
        type=int,
        default=5,
        help="Maximum same-target graveyard DPO pairs per winning entry (default: 5)",
    )
    parser.add_argument(
        "--min-score-margin",
        type=float,
        default=0.02,
        help="Minimum composite_score gain for non-graveyard parent-chain DPO pairs (default: 0.02)",
    )
    parser.add_argument(
        "--require-explicit-biosecurity",
        action="store_true",
        help="Exclude records missing an explicit biosecurity_status/biosecurity_review_status field",
    )
    parser.add_argument(
        "--no-refinement-sft",
        action="store_true",
        help="Only emit standard winner SFT rows (skip parent-chain refinement SFT rows)",
    )
    parser.add_argument(
        "--skip-program-md",
        action="store_true",
        help="Skip fetching /targets/{slug}/program.md in API mode",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.fixture is not None:
        bundles = load_bundles_from_fixture(args.fixture)
        if args.targets:
            wanted = {t.strip() for t in args.targets if t.strip()}
            bundles = [
                b
                for b in bundles
                if str((b.get("target") or b).get("slug") or "") in wanted
            ]
        source_mode = "fixture"
        source_ref = str(args.fixture)
    else:
        bundles = fetch_bundles_from_api(
            args.api_base,
            target_slugs=args.targets,
            track=args.track,
            tier=args.tier,
            target_limit=max(1, args.target_limit),
            submissions_limit=max(1, min(100, args.submissions_limit)),
            graveyard_limit=max(1, min(200, args.graveyard_limit)),
            fetch_program_md=not args.skip_program_md,
        )
        source_mode = "api"
        source_ref = args.api_base.rstrip("/")

    manifest = export_dataset(
        bundles,
        args.out_dir,
        source_mode=source_mode,
        source_ref=source_ref,
        require_explicit_clearance=args.require_explicit_biosecurity,
        max_pairs_per_winner=max(0, args.max_pairs_per_winner),
        min_score_margin=max(0.0, args.min_score_margin),
        include_refinement_sft=not args.no_refinement_sft,
    )
    counts = manifest["counts"]
    print(
        f"[distill] targets={counts['targets_scanned']} "
        f"sft={counts['sft_total']} dpo={counts['dpo_total']} "
        f"excluded_clearance={counts['records_excluded_clearance']} "
        f"out={args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
