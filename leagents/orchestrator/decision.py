"""Promotion decision logic (DESIGN.md §2).

A pure function so the loop's core control decision is unit-testable
and never delegated to an LLM.
"""

from __future__ import annotations

from enum import Enum

import math

from leagents.config import ThresholdConfig


class Decision(str, Enum):
    PROMOTE = "promote"
    ITERATE = "iterate"
    ESCALATE = "escalate"
    ROLLBACK = "rollback"


def _significant(candidate: float, baseline: float, n: int) -> bool:
    """Two-proportion z-test at ~95%. ``n`` is episodes per arm."""
    if n <= 0:
        return True
    p = min(max((candidate + baseline) / 2.0, 1e-6), 1 - 1e-6)
    se = math.sqrt(2.0 * p * (1.0 - p) / n)
    if se == 0:
        return candidate > baseline
    return (candidate - baseline) / se >= 1.96


def decide(
    candidate: float,
    baseline: float | None,
    history: list[float],
    thresholds: ThresholdConfig,
    n_episodes: int | None = None,
) -> Decision:
    """Decide the loop's next move from eval success rates (fractions in [0, 1]).

    ``candidate`` is the current cycle's checkpoint score, ``baseline`` the
    blessed checkpoint's score (None on the first cycle — the first working
    checkpoint becomes the baseline by definition), ``history`` the scores of
    prior non-promoted candidates on the current policy rung, oldest first.
    """
    if baseline is None:
        return Decision.PROMOTE
    delta = candidate - baseline
    if delta >= thresholds.promote_delta:
        n = n_episodes or 0
        if thresholds.min_eval_episodes and n < thresholds.min_eval_episodes:
            return Decision.ITERATE
        if thresholds.require_significant_delta and not _significant(candidate, baseline, n):
            return Decision.ITERATE
        return Decision.PROMOTE
    if delta <= -thresholds.regression_delta:
        return Decision.ROLLBACK
    window = history + [candidate]
    if len(window) >= thresholds.plateau_cycles and all(
        abs(score - baseline) < thresholds.plateau_epsilon
        for score in window[-thresholds.plateau_cycles :]
    ):
        # A plateau below the floor means the policy never got off the
        # ground — that is under-training, not a policy ceiling.
        if baseline < thresholds.escalate_floor:
            return Decision.ITERATE
        return Decision.ESCALATE
    return Decision.ITERATE
