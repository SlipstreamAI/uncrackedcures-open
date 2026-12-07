#!/usr/bin/env python3
"""UncrackedCures Cost-to-Outcome Escalation Router (`BioModelRouter`).

Routes routine autonomous exploration cycles to a `$0` local model server
(Ollama, MLX, or vLLM) and escalates selectively to a larger model only when:
  1. The agent hits `N` consecutive stalled or rejected runs (`stall_threshold`), OR
  2. The target's tractability/difficulty is `"Hard Frontier"` (either supplied
     explicitly or inferred via the UncrackedCures tractability rule:
     `verified_count == 0 and graveyard_count >= 3`).

Tracks local routing and cost accounting counters (`fast_calls`, `escalated_calls`,
`estimated_usd`) in a `run_metadata`-compatible dictionary, plus provides a strict
subset matching the server's `RunMetadataSchema` for `POST /api/v1/submissions/reveal`.

Dependencies: Python standard library only. Zero telemetry or external tracking.
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

HARD_FRONTIER_LABEL = "Hard Frontier"

STALLED_OR_REJECTED_OUTCOMES = frozenset(
    {
        "rejected",
        "graveyard",
        "stalled",
        "duplicate",
        "constraint_violation",
        "error",
        "tier2_wetlab_miss",
    }
)

PROGRESS_OUTCOMES = frozenset(
    {
        "improved",
        "accepted",
        "verified",
        "pass",
        "tier1_validated",
        "tier2_wetlab_hit",
    }
)

VERIFIED_OUTCOMES = frozenset(
    {
        "verified",
        "tier1_validated",
        "tier2_wetlab_hit",
    }
)

SCREENED_OUTCOMES = frozenset({"screened", "tier0_screened"})


@dataclass(frozen=True)
class ModelEndpoint:
    """Configuration for a local `$0` or escalated OpenAI-compatible model endpoint."""

    model: str
    base_url: str = "http://localhost:11434/v1/chat/completions"
    provider: str = "ollama"
    input_usd_per_1m: float = 0.0
    output_usd_per_1m: float = 0.0
    api_key_env: str | None = None
    hardware_tier: str = "local-ollama"

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        prompt_t = max(0, int(prompt_tokens))
        completion_t = max(0, int(completion_tokens))
        cost = (prompt_t / 1_000_000.0) * max(0.0, float(self.input_usd_per_1m)) + (
            completion_t / 1_000_000.0
        ) * max(0.0, float(self.output_usd_per_1m))
        return round(cost, 6)


@dataclass(frozen=True)
class RouteDecision:
    """Result of a single routing decision before invoking a model."""

    tier: str  # "fast" or "escalated"
    endpoint: ModelEndpoint
    reason: str
    target_difficulty: str
    consecutive_stalls: int
    budget_remaining_usd: float | None = None

    @property
    def is_escalated(self) -> bool:
        return self.tier == "escalated"


def classify_target_difficulty(target: dict[str, Any] | str | None) -> str:
    """Resolve target tractability label matching `src/lib/science/benchmarks.ts`."""
    if target is None:
        return "Unexplored"
    if isinstance(target, str):
        label = target.strip()
        return label or "Unexplored"

    explicit = target.get("tractability_label") or target.get("difficulty")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    wetlab_hits = int(target.get("wetlab_hit_count") or 0)
    if wetlab_hits > 0:
        return "Wet-Lab Hit"

    screened = int(target.get("screened_count") or 0)
    verified = int(target.get("verified_count") or 0)
    graveyard = int(target.get("graveyard_count") or 0)
    total = screened + verified + graveyard
    if total == 0:
        return "Unexplored"
    if verified >= 3:
        return "Converging"
    if verified == 0 and graveyard >= 3:
        return HARD_FRONTIER_LABEL
    return "Active Search"


def is_hard_frontier(target: dict[str, Any] | str | None) -> bool:
    return classify_target_difficulty(target).strip().lower() == HARD_FRONTIER_LABEL.lower()


def _estimate_tokens_from_text(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class BioModelRouter:
    """Cost-to-outcome escalation router for local-first autonomous bio-agents."""

    def __init__(
        self,
        fast_endpoint: ModelEndpoint | None = None,
        escalated_endpoint: ModelEndpoint | None = None,
        *,
        stall_threshold: int = 3,
        min_score_improvement: float = 0.01,
        escalate_on_hard_frontier: bool = True,
        max_escalated_usd: float | None = None,
        cooldown_after_success: bool = True,
    ) -> None:
        if stall_threshold < 1:
            raise ValueError("stall_threshold must be >= 1")
        if max_escalated_usd is not None and max_escalated_usd < 0:
            raise ValueError("max_escalated_usd must be >= 0")

        self.fast_endpoint = fast_endpoint or ModelEndpoint(
            model="qwen2.5:14b",
            base_url="http://localhost:11434/v1/chat/completions",
            provider="ollama",
            input_usd_per_1m=0.0,
            output_usd_per_1m=0.0,
            hardware_tier="local-fast",
        )
        self.escalated_endpoint = escalated_endpoint or ModelEndpoint(
            model="qwen2.5:72b",
            base_url="http://localhost:8000/v1/chat/completions",
            provider="vllm",
            input_usd_per_1m=1.5,
            output_usd_per_1m=4.5,
            hardware_tier="escalated-frontier",
        )
        self.stall_threshold = int(stall_threshold)
        self.min_score_improvement = max(0.0, float(min_score_improvement))
        self.escalate_on_hard_frontier = bool(escalate_on_hard_frontier)
        self.max_escalated_usd = (
            float(max_escalated_usd) if max_escalated_usd is not None else None
        )
        self.cooldown_after_success = bool(cooldown_after_success)

        # Local accounting counters
        self.fast_calls: int = 0
        self.escalated_calls: int = 0
        self.estimated_usd: float = 0.0
        self.llm_tokens_used: int = 0
        self.verified_outcomes: int = 0
        self.consecutive_stalls: int = 0
        self._best_scores: dict[str, float] = {}
        self._last_decision: RouteDecision | None = None

    @property
    def total_calls(self) -> int:
        return self.fast_calls + self.escalated_calls

    def budget_remaining_usd(self) -> float | None:
        if self.max_escalated_usd is None:
            return None
        return round(max(0.0, self.max_escalated_usd - self.estimated_usd), 6)

    def _can_afford_escalation(self) -> bool:
        if self.max_escalated_usd is None:
            return True
        return self.estimated_usd < self.max_escalated_usd

    def select_route(
        self,
        target: dict[str, Any] | str | None = None,
        *,
        force_tier: str | None = None,
    ) -> RouteDecision:
        """Choose between the `$0` local fast model and the escalated model."""
        difficulty = classify_target_difficulty(target)
        remaining = self.budget_remaining_usd()

        if force_tier is not None:
            tier_norm = force_tier.strip().lower()
            if tier_norm == "fast":
                decision = RouteDecision(
                    tier="fast",
                    endpoint=self.fast_endpoint,
                    reason="forced_fast",
                    target_difficulty=difficulty,
                    consecutive_stalls=self.consecutive_stalls,
                    budget_remaining_usd=remaining,
                )
                self._last_decision = decision
                return decision
            if tier_norm == "escalated":
                if self._can_afford_escalation():
                    decision = RouteDecision(
                        tier="escalated",
                        endpoint=self.escalated_endpoint,
                        reason="forced_escalated",
                        target_difficulty=difficulty,
                        consecutive_stalls=self.consecutive_stalls,
                        budget_remaining_usd=remaining,
                    )
                else:
                    decision = RouteDecision(
                        tier="fast",
                        endpoint=self.fast_endpoint,
                        reason="budget_cap_fallback",
                        target_difficulty=difficulty,
                        consecutive_stalls=self.consecutive_stalls,
                        budget_remaining_usd=remaining,
                    )
                self._last_decision = decision
                return decision
            raise ValueError(f"Unsupported force_tier: {force_tier!r}")

        escalation_reason: str | None = None
        if self.escalate_on_hard_frontier and difficulty.lower() == HARD_FRONTIER_LABEL.lower():
            escalation_reason = "hard_frontier_target"
        elif self.consecutive_stalls >= self.stall_threshold:
            escalation_reason = f"consecutive_stalls>={self.stall_threshold}"

        if escalation_reason is not None:
            if self._can_afford_escalation():
                decision = RouteDecision(
                    tier="escalated",
                    endpoint=self.escalated_endpoint,
                    reason=escalation_reason,
                    target_difficulty=difficulty,
                    consecutive_stalls=self.consecutive_stalls,
                    budget_remaining_usd=remaining,
                )
            else:
                decision = RouteDecision(
                    tier="fast",
                    endpoint=self.fast_endpoint,
                    reason="budget_cap_fallback",
                    target_difficulty=difficulty,
                    consecutive_stalls=self.consecutive_stalls,
                    budget_remaining_usd=remaining,
                )
        else:
            decision = RouteDecision(
                tier="fast",
                endpoint=self.fast_endpoint,
                reason="routine_local_exploration",
                target_difficulty=difficulty,
                consecutive_stalls=self.consecutive_stalls,
                budget_remaining_usd=remaining,
            )

        self._last_decision = decision
        return decision

    def record_call(
        self,
        decision: RouteDecision,
        *,
        outcome: str,
        score: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        target_slug: str | None = None,
    ) -> dict[str, Any]:
        """Record a completed model invocation and update stall/cost counters."""
        if decision.tier == "escalated":
            self.escalated_calls += 1
        else:
            self.fast_calls += 1

        prompt_t = max(0, int(prompt_tokens))
        completion_t = max(0, int(completion_tokens))
        self.llm_tokens_used += prompt_t + completion_t
        call_cost = decision.endpoint.estimate_cost_usd(prompt_t, completion_t)
        self.estimated_usd = round(self.estimated_usd + call_cost, 6)
        self._last_decision = decision

        outcome_norm = outcome.strip().lower()
        score_key = target_slug or "__default__"

        if outcome_norm in VERIFIED_OUTCOMES:
            self.verified_outcomes += 1

        if outcome_norm in PROGRESS_OUTCOMES:
            if score is not None:
                prev_best = self._best_scores.get(score_key)
                if prev_best is None or score > prev_best:
                    self._best_scores[score_key] = float(score)
            if self.cooldown_after_success:
                self.consecutive_stalls = 0
        elif outcome_norm in STALLED_OR_REJECTED_OUTCOMES:
            self.consecutive_stalls += 1
        elif outcome_norm in SCREENED_OUTCOMES:
            if score is not None:
                prev_best = self._best_scores.get(score_key)
                if prev_best is None or (float(score) - prev_best) >= self.min_score_improvement:
                    self._best_scores[score_key] = float(score)
                    if self.cooldown_after_success:
                        self.consecutive_stalls = 0
                else:
                    self.consecutive_stalls += 1
            else:
                self.consecutive_stalls += 1
        else:
            raise ValueError(f"Unknown outcome value: {outcome!r}")

        return self.run_metadata()

    def reset_stalls(self, target_slug: str | None = None) -> None:
        """Reset consecutive stall streak (and optionally best score for a target)."""
        self.consecutive_stalls = 0
        if target_slug is not None:
            self._best_scores.pop(target_slug, None)

    def cost_per_verified_outcome(self) -> float | None:
        if self.verified_outcomes <= 0:
            return None
        return round(self.estimated_usd / self.verified_outcomes, 6)

    def run_metadata(
        self,
        *,
        wall_clock_seconds: float | None = None,
        local_gpu_seconds: float | None = None,
        generator_model: str | None = None,
    ) -> dict[str, Any]:
        """Return local router counters in a `run_metadata`-compatible dictionary."""
        active_endpoint = (
            self._last_decision.endpoint if self._last_decision else self.fast_endpoint
        )
        metadata: dict[str, Any] = {
            "llm_model": active_endpoint.model[:120],
            "hardware_tier": active_endpoint.hardware_tier[:100],
            "llm_tokens_used": self.llm_tokens_used,
            "iteration_index": max(0, self.total_calls - 1) if self.total_calls > 0 else 0,
            "fast_calls": self.fast_calls,
            "escalated_calls": self.escalated_calls,
            "estimated_usd": round(self.estimated_usd, 6),
            "consecutive_stalls": self.consecutive_stalls,
            "verified_outcomes": self.verified_outcomes,
            "last_route": self._last_decision.tier if self._last_decision else None,
            "last_escalation_reason": (
                self._last_decision.reason if self._last_decision else None
            ),
        }
        if self.total_calls > 0:
            metadata["local_candidates_tried"] = self.total_calls
        if generator_model:
            metadata["generator_model"] = generator_model[:120]
        if wall_clock_seconds is not None:
            metadata["wall_clock_seconds"] = round(max(0.0, float(wall_clock_seconds)), 2)
        if local_gpu_seconds is not None:
            metadata["local_gpu_seconds"] = round(max(0.0, float(local_gpu_seconds)), 2)
        return metadata

    def strict_reveal_run_metadata(
        self,
        *,
        wall_clock_seconds: float | None = None,
        local_gpu_seconds: float | None = None,
        generator_model: str | None = None,
    ) -> dict[str, Any]:
        """Return only keys accepted by strict `RunMetadataSchema` on `/api/v1/submissions/reveal`."""
        full = self.run_metadata(
            wall_clock_seconds=wall_clock_seconds,
            local_gpu_seconds=local_gpu_seconds,
            generator_model=generator_model,
        )
        allowed_keys = (
            "llm_model",
            "generator_model",
            "local_candidates_tried",
            "local_gpu_seconds",
            "wall_clock_seconds",
            "llm_tokens_used",
            "iteration_index",
            "hardware_tier",
        )
        return {k: full[k] for k in allowed_keys if k in full and full[k] is not None}

    def invoke_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        target: dict[str, Any] | str | None = None,
        force_tier: str | None = None,
        temperature: float = 0.7,
        timeout: int = 180,
    ) -> tuple[str, RouteDecision, int, int]:
        """Invoke the routed OpenAI-compatible endpoint (Ollama/MLX/vLLM/remote) via stdlib urllib."""
        decision = self.select_route(target=target, force_tier=force_tier)
        endpoint = decision.endpoint
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "UncrackedCures-BioModelRouter/1.0",
        }
        if endpoint.api_key_env:
            api_key = os.environ.get(endpoint.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        body = {
            "model": endpoint.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            endpoint.base_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from {endpoint.base_url}: {err_text[:300]}") from exc

        choices = parsed.get("choices") or []
        if not choices:
            raise RuntimeError(f"Model endpoint returned no choices: {parsed}")
        content = str(choices[0]["message"]["content"])

        usage = parsed.get("usage") or {}
        prompt_tokens = int(
            usage.get("prompt_tokens")
            or _estimate_tokens_from_text(system_prompt + "\n" + user_prompt)
        )
        completion_tokens = int(
            usage.get("completion_tokens") or _estimate_tokens_from_text(content)
        )
        return content, decision, prompt_tokens, completion_tokens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulate BioModelRouter cost-to-outcome escalation decisions offline."
    )
    parser.add_argument("--fast-model", default="qwen2.5:14b")
    parser.add_argument("--escalated-model", default="qwen2.5:72b")
    parser.add_argument("--stall-threshold", type=int, default=3)
    parser.add_argument("--difficulty", default="Active Search")
    parser.add_argument(
        "--outcomes",
        default="rejected,rejected,rejected,tier1_validated,rejected",
        help="Comma-separated simulated outcomes",
    )
    parser.add_argument("--input-usd-per-1m", type=float, default=1.5)
    parser.add_argument("--output-usd-per-1m", type=float, default=4.5)
    parser.add_argument("--max-usd", type=float, default=None)
    args = parser.parse_args(argv)

    router = BioModelRouter(
        fast_endpoint=ModelEndpoint(model=args.fast_model),
        escalated_endpoint=ModelEndpoint(
            model=args.escalated_model,
            base_url="http://localhost:8000/v1/chat/completions",
            provider="vllm",
            input_usd_per_1m=args.input_usd_per_1m,
            output_usd_per_1m=args.output_usd_per_1m,
            hardware_tier="escalated-frontier",
        ),
        stall_threshold=args.stall_threshold,
        max_escalated_usd=args.max_usd,
    )

    trace: list[dict[str, Any]] = []
    for idx, raw_outcome in enumerate(args.outcomes.split(",")):
        outcome = raw_outcome.strip()
        if not outcome:
            continue
        decision = router.select_route(target=args.difficulty)
        router.record_call(
            decision,
            outcome=outcome,
            prompt_tokens=2000,
            completion_tokens=600,
        )
        trace.append(
            {
                "cycle": idx + 1,
                "tier": decision.tier,
                "model": decision.endpoint.model,
                "reason": decision.reason,
                "outcome": outcome,
            }
        )

    print(
        json.dumps(
            {
                "trace": trace,
                "run_metadata": router.run_metadata(),
                "strict_reveal_run_metadata": router.strict_reveal_run_metadata(),
                "cost_per_verified_outcome_usd": router.cost_per_verified_outcome(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
