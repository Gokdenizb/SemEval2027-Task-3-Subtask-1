"""
Assign dated usages to ordered time periods for Subtask 1b.

Periods are determined independently per language because each language in
SemEval-2027 Task 3 has its own historical span split into ten periods.
When source rows already carry an explicit grouping/period label, those
labels are preserved in chronological order; otherwise years are binned
into equal-width intervals (or split by explicit year boundaries).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from semeval_dwsi.config import DynamicsSettings
from semeval_dwsi.data.schema import Usage


@dataclass(frozen=True)
class LanguagePeriods:
    """Ordered period names and usage-to-period index map for one language."""

    language: str
    labels: tuple[str, ...]
    index_by_usage_id: dict[str, int]


def assign_periods(
    usages: Sequence[Usage], settings: DynamicsSettings
) -> dict[str, LanguagePeriods]:
    """
    Map every usage to a chronologically ordered period index per language.

    Inputs:
        usages: Usage records covering one or more languages.
        settings: Period mode, target period count, and optional explicit
            interior year boundaries.

    Outputs:
        Mapping from language code to LanguagePeriods. Period indices
        range from 0 to len(labels) - 1 in chronological order.

    Raises:
        ValueError: period_mode is "grouping" and at least one usage lacks
            a grouping value, or a language has fewer than two periods when
            grouping is required.
    """
    by_language: dict[str, list[Usage]] = {}
    for usage in usages:
        by_language.setdefault(usage.language, []).append(usage)
    result: dict[str, LanguagePeriods] = {}
    for language, members in by_language.items():
        result[language] = _assign_language_periods(language, members, settings)
    return result


def _assign_language_periods(
    language: str, usages: Sequence[Usage], settings: DynamicsSettings
) -> LanguagePeriods:
    """
    Build ordered period assignments for all usages of one language.

    Inputs:
        language: Language code.
        usages: Non-empty sequence of usages for this language.
        settings: Dynamics settings.

    Outputs:
        LanguagePeriods with chronologically ordered labels.
    """
    if settings.period_boundaries is not None:
        return _periods_from_boundaries(language, usages, settings.period_boundaries)
    all_grouped = all(usage.grouping is not None for usage in usages)
    if settings.period_mode == "grouping":
        if not all_grouped:
            missing = [u.usage_id for u in usages if u.grouping is None][:5]
            raise ValueError(
                f"period_mode='grouping' requires a period/grouping column on every "
                f"{language} usage; missing on {', '.join(missing)}."
            )
        return _periods_from_grouping(language, usages)
    if settings.period_mode == "auto" and all_grouped:
        return _periods_from_grouping(language, usages)
    return _periods_from_year_bins(language, usages, settings.n_periods)


def _periods_from_grouping(
    language: str, usages: Sequence[Usage]
) -> LanguagePeriods:
    """
    Use explicit grouping labels from the dataset, sorted chronologically.

    Inputs:
        language: Language code.
        usages: Usages where every record has a non-None grouping string.

    Outputs:
        LanguagePeriods ordered by numeric prefix when every label carries
        one, otherwise by the earliest publication year in each group.
    """
    min_year_by_group: dict[str, int] = {}
    for usage in usages:
        assert usage.grouping is not None
        group = usage.grouping
        if group not in min_year_by_group or usage.year < min_year_by_group[group]:
            min_year_by_group[group] = usage.year

    groups = list(min_year_by_group.keys())
    parsed_keys = {group: _leading_number(group) for group in groups}
    if all(value is not None for value in parsed_keys.values()):
        ordered = tuple(sorted(groups, key=lambda g: (parsed_keys[g], g)))
    else:
        ordered = tuple(sorted(groups, key=lambda g: (min_year_by_group[g], g)))
    label_to_index = {label: index for index, label in enumerate(ordered)}
    index_by_id = {
        usage.usage_id: label_to_index[usage.grouping]  # type: ignore[index]
        for usage in usages
    }
    return LanguagePeriods(
        language=language,
        labels=ordered,
        index_by_usage_id=index_by_id,
    )


def _periods_from_boundaries(
    language: str, usages: Sequence[Usage], boundaries: tuple[int, ...]
) -> LanguagePeriods:
    """
    Assign usages to periods using explicit strictly increasing year cutoffs.

    Inputs:
        language: Language code.
        usages: Usages for this language.
        boundaries: K interior year cutoffs producing K + 1 periods:
            (-inf, b_0), [b_0, b_1), ..., [b_{K-1}, +inf).

    Outputs:
        LanguagePeriods with readable boundary labels.
    """
    labels: list[str] = [f"<{boundaries[0]}"]
    for left, right in zip(boundaries, boundaries[1:]):
        labels.append(f"{left}-{right - 1}")
    labels.append(f">={boundaries[-1]}")
    index_by_id = {
        usage.usage_id: bisect_right(boundaries, usage.year) for usage in usages
    }
    return LanguagePeriods(
        language=language,
        labels=tuple(labels),
        index_by_usage_id=index_by_id,
    )


def _periods_from_year_bins(
    language: str, usages: Sequence[Usage], n_periods: int
) -> LanguagePeriods:
    """
    Split a language's [min_year, max_year] span into equal-width bins.

    Inputs:
        language: Language code.
        usages: Usages for this language.
        n_periods: Number of bins (e.g., 10 for SemEval-2027 Task 3).

    Outputs:
        LanguagePeriods with n_periods bins. When all usages share a single
        year, they are placed in period 0 and the remaining bins stay empty.
    """
    years = [usage.year for usage in usages]
    min_year = min(years)
    max_year = max(years)
    span = max_year - min_year
    if span == 0:
        labels = tuple(f"p{i + 1}" for i in range(n_periods))
        return LanguagePeriods(
            language=language,
            labels=labels,
            index_by_usage_id={usage.usage_id: 0 for usage in usages},
        )
    # Inclusive span [min_year, max_year] divided into n_periods equal-width bins.
    width = (span + 1) / n_periods
    labels_list: list[str] = []
    for index in range(n_periods):
        start = int(min_year + index * width)
        end = int(min_year + (index + 1) * width) - 1
        if index == n_periods - 1:
            end = max_year
        labels_list.append(f"{start}-{max(start, end)}")
    index_by_id: dict[str, int] = {}
    for usage in usages:
        raw_bin = int((usage.year - min_year) / width)
        bin_index = min(max(raw_bin, 0), n_periods - 1)
        index_by_id[usage.usage_id] = bin_index
    return LanguagePeriods(
        language=language,
        labels=tuple(labels_list),
        index_by_usage_id=index_by_id,
    )


def _leading_number(label: str) -> int | None:
    """
    Extract an integer ordering key from a period label when unambiguous.

    Examples: "1", "P2", "period_10", "1880-1895" -> 1, 2, 10, 1880.
    """
    match = re.search(r"(-?\d+)", label.strip())
    if match is None:
        return None
    return int(match.group(1))
