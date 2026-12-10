"""
Compute consecutive-period Jensen-Shannon Divergence and word change scores.

For each target word, Subtask 1b measures how its sense distribution
evolves across consecutive time periods (P_t, P_{t+1}). Those consecutive
JSD values are aggregated (mean by default) into a single semantic change
score used to rank target words within each language.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from semeval_dwsi.config import DynamicsSettings
from semeval_dwsi.data.schema import Assignment, Usage
from semeval_dwsi.dynamics.distributions import (
    WordDistributions,
    build_all_distributions,
)
from semeval_dwsi.dynamics.periods import LanguagePeriods, assign_periods


@dataclass(frozen=True)
class WordChange:
    """Semantic change score and per-step JSD diagnostics for one word."""

    language: str
    target: str
    change_score: float
    period_jsds: tuple[float | None, ...]
    n_usages: int
    n_senses: int
    n_active_periods: int


def jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
    *,
    base: float = 2.0,
    squared: bool = True,
) -> float:
    """
    Compute Jensen-Shannon divergence (or distance) between two distributions.

    Inputs:
        p: Probability vector summing to 1, non-negative.
        q: Probability vector of the same shape summing to 1, non-negative.
        base: Logarithm base. Base 2 bounds JSD to [0, 1].
        squared: When True (default), returns the Jensen-Shannon divergence
            JSD(p || q). When False, returns the Jensen-Shannon distance
            sqrt(JSD(p || q)).

    Outputs:
        Non-negative scalar divergence (or distance).
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1:
        raise ValueError("p and q must be 1-D arrays of the same length.")
    if p_arr.size == 0:
        raise ValueError("Distributions must be non-empty.")
    m = 0.5 * (p_arr + q_arr)
    log_base = math.log(base)
    kl_pm = _kl_divergence(p_arr, m, log_base)
    kl_qm = _kl_divergence(q_arr, m, log_base)
    jsd = max(0.0, 0.5 * (kl_pm + kl_qm))
    if not squared:
        return math.sqrt(jsd)
    return jsd


def _kl_divergence(p: np.ndarray, m: np.ndarray, log_base: float) -> float:
    """Compute sum_{p_i > 0} p_i * log_b(p_i / m_i)."""
    mask = p > 0.0
    if not np.any(mask):
        return 0.0
    return float(np.sum(p[mask] * np.log(p[mask] / m[mask])) / log_base)


def score_word_change(
    word_dist: WordDistributions, settings: DynamicsSettings
) -> WordChange:
    """
    Aggregate consecutive-period JSD values into one word change score.

    Inputs:
        word_dist: Per-period sense distributions for one word.
        settings: JSD base, squared flag, and aggregation rule.

    Outputs:
        WordChange containing the aggregated change_score and each
        consecutive pair's JSD (or None when either period was skipped).
    """
    n_periods = word_dist.distributions.shape[0]
    pair_jsds: list[float | None] = []
    valid_jsds: list[float] = []

    for period_idx in range(n_periods - 1):
        p = word_dist.distributions[period_idx]
        q = word_dist.distributions[period_idx + 1]
        if np.isnan(p).any() or np.isnan(q).any():
            pair_jsds.append(None)
            continue
        value = jensen_shannon_divergence(
            p, q, base=settings.jsd_base, squared=settings.jsd_squared
        )
        pair_jsds.append(value)
        valid_jsds.append(value)

    if not valid_jsds:
        change_score = 0.0
    elif settings.aggregation == "mean":
        change_score = sum(valid_jsds) / len(valid_jsds)
    elif settings.aggregation == "sum":
        change_score = sum(valid_jsds)
    elif settings.aggregation == "max":
        change_score = max(valid_jsds)
    else:
        raise ValueError(f"Unsupported aggregation: {settings.aggregation!r}.")

    active_periods = int(np.sum(word_dist.period_totals > 0.0))
    total_usages = int(round(float(word_dist.period_totals.sum())))
    return WordChange(
        language=word_dist.language,
        target=word_dist.target,
        change_score=float(change_score),
        period_jsds=tuple(pair_jsds),
        n_usages=total_usages,
        n_senses=len(word_dist.senses),
        n_active_periods=active_periods,
    )


def compute_word_changes(
    usages: Sequence[Usage],
    assignments: Sequence[Assignment],
    settings: DynamicsSettings,
    language_periods: Mapping[str, LanguagePeriods] | None = None,
) -> list[WordChange]:
    """
    Compute Subtask 1b change scores from usages and Track 1a assignments.

    Inputs:
        usages: Usage records providing publication years or period labels.
        assignments: Sense assignments joined by usage_id.
        settings: Dynamics settings.
        language_periods: Optional precomputed period assignments.

    Outputs:
        One WordChange per target word, in first-seen word order.
    """
    senses_by_id = {item.usage_id: item.senses for item in assignments}
    if len(senses_by_id) != len(assignments):
        raise ValueError("Assignment usage ids must be unique.")
    missing = [u.usage_id for u in usages if u.usage_id not in senses_by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"Missing assignments for {len(missing)} usages, including {preview}."
        )
    periods = (
        language_periods
        if language_periods is not None
        else assign_periods(usages, settings)
    )
    distributions = build_all_distributions(
        usages, senses_by_id, settings, language_periods=periods
    )
    return [score_word_change(word_dist, settings) for word_dist in distributions]


def compute_gold_changes(
    usages: Sequence[Usage],
    settings: DynamicsSettings,
    language_periods: Mapping[str, LanguagePeriods] | None = None,
) -> list[WordChange]:
    """
    Compute gold Subtask 1b change scores from Usage.gold_senses.

    Inputs:
        usages: Usage records, some or all of which carry gold_senses.
        settings: Dynamics settings.
        language_periods: Optional period mapping derived from all usages so
            gold and predicted scores share identical period bins.

    Outputs:
        One WordChange per target word that has at least one gold-labeled usage.
    """
    periods = (
        language_periods
        if language_periods is not None
        else assign_periods(usages, settings)
    )
    gold_by_id = {
        usage.usage_id: usage.gold_senses
        for usage in usages
        if usage.gold_senses
    }
    distributions = build_all_distributions(
        usages, gold_by_id, settings, language_periods=periods
    )
    return [score_word_change(word_dist, settings) for word_dist in distributions]


def rank_changes_by_language(
    changes: Sequence[WordChange],
) -> dict[str, list[WordChange]]:
    """
    Rank words from highest to lowest semantic change inside each language.

    Inputs:
        changes: WordChange records across one or more languages.

    Outputs:
        Mapping from language code (sorted) to WordChange list ordered by
        descending change_score, breaking ties alphabetically by target.
    """
    grouped: dict[str, list[WordChange]] = {}
    for item in changes:
        grouped.setdefault(item.language, []).append(item)
    return {
        language: sorted(
            items, key=lambda entry: (-entry.change_score, entry.target.casefold())
        )
        for language, items in sorted(grouped.items())
    }
