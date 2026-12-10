"""
Build smoothed per-period sense distributions for each target word.

Each usage contributes its assigned sense(s) to the count vector of its
time period. With small additive smoothing (alpha > 0), sparse periods
avoid zero-probability spikes while preserving the dominant sense signal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from semeval_dwsi.config import DynamicsSettings
from semeval_dwsi.data.schema import Usage
from semeval_dwsi.dynamics.periods import LanguagePeriods, assign_periods


@dataclass(frozen=True)
class WordDistributions:
    """
    Per-period sense counts and normalized distributions for one target word.

    counts has shape (T, K) with raw (weighted) usage counts before smoothing.
    distributions has shape (T, K) where each active period row sums to 1.
    Empty periods (period_totals[t] == 0) have NaN rows when
    empty_period_policy == "skip", or uniform rows when "uniform".
    """

    language: str
    target: str
    periods: tuple[str, ...]
    senses: tuple[str, ...]
    counts: np.ndarray
    distributions: np.ndarray
    period_totals: np.ndarray


def build_all_distributions(
    usages: Sequence[Usage],
    senses_by_id: Mapping[str, tuple[str, ...]],
    settings: DynamicsSettings,
    language_periods: Mapping[str, LanguagePeriods] | None = None,
) -> list[WordDistributions]:
    """
    Build per-period sense distributions for every target word.

    Inputs:
        usages: Usage records to include (typically all usages for predicted
            assignments, or labeled usages for gold senses).
        senses_by_id: Mapping from usage_id to non-empty sense tuple.
            Usages missing from senses_by_id are ignored.
        settings: Dynamics settings controlling periods, smoothing, and
            multi-sense weighting.
        language_periods: Optional precomputed period mapping. Supplying it
            ensures gold and predicted distributions share identical period
            boundaries even when gold labels cover a subset of usages.

    Outputs:
        One WordDistributions per (language, target) word that has at least
        one sense-labeled usage, in first-seen word order.
    """
    periods_map = (
        dict(language_periods)
        if language_periods is not None
        else assign_periods(usages, settings)
    )
    grouped: dict[tuple[str, str], list[Usage]] = {}
    order: list[tuple[str, str]] = []
    for usage in usages:
        if usage.usage_id not in senses_by_id:
            continue
        key = usage.group_key()
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(usage)

    results: list[WordDistributions] = []
    for key in order:
        members = grouped[key]
        language = key[0]
        target = members[0].target
        lang_periods = periods_map[language]
        results.append(
            build_word_distributions(
                language=language,
                target=target,
                usages=members,
                senses_by_id=senses_by_id,
                language_periods=lang_periods,
                settings=settings,
            )
        )
    return results


def build_word_distributions(
    language: str,
    target: str,
    usages: Sequence[Usage],
    senses_by_id: Mapping[str, tuple[str, ...]],
    language_periods: LanguagePeriods,
    settings: DynamicsSettings,
) -> WordDistributions:
    """
    Build smoothed per-period sense distributions for a single target word.

    Inputs:
        language: Language code.
        target: Display target lemma.
        usages: Usages belonging to this word.
        senses_by_id: Usage id to sense tuple.
        language_periods: Period labels and usage_id -> period index map.
        settings: Smoothing, multi-sense weighting, and empty-period policy.

    Outputs:
        WordDistributions for this target word.
    """
    sense_vocab: list[str] = []
    seen_senses: set[str] = set()
    for usage in usages:
        senses = senses_by_id.get(usage.usage_id)
        if not senses:
            continue
        for sense in senses:
            if sense not in seen_senses:
                seen_senses.add(sense)
                sense_vocab.append(sense)
    if not sense_vocab:
        raise ValueError(f"Word {language}/{target} has no sense labels.")

    sense_to_col = {sense: col for col, sense in enumerate(sense_vocab)}
    n_periods = len(language_periods.labels)
    n_senses = len(sense_vocab)
    counts = np.zeros((n_periods, n_senses), dtype=np.float64)

    for usage in usages:
        senses = senses_by_id.get(usage.usage_id)
        if not senses:
            continue
        period_idx = language_periods.index_by_usage_id[usage.usage_id]
        weight = (
            1.0 / len(senses)
            if settings.multi_sense_weighting == "fractional"
            else 1.0
        )
        for sense in senses:
            counts[period_idx, sense_to_col[sense]] += weight

    period_totals = counts.sum(axis=1)
    distributions = np.full((n_periods, n_senses), np.nan, dtype=np.float64)
    alpha = settings.smoothing_alpha

    for period_idx in range(n_periods):
        if period_totals[period_idx] == 0.0:
            if settings.empty_period_policy == "uniform":
                distributions[period_idx] = np.full(
                    n_senses, 1.0 / n_senses, dtype=np.float64
                )
            continue
        smoothed = counts[period_idx] + alpha
        distributions[period_idx] = smoothed / smoothed.sum()

    return WordDistributions(
        language=language,
        target=target,
        periods=language_periods.labels,
        senses=tuple(sense_vocab),
        counts=counts,
        distributions=distributions,
        period_totals=period_totals,
    )
