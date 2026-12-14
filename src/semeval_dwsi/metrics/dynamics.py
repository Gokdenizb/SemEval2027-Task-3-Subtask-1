"""
Spearman rank correlation evaluation for Subtask 1b (Sense Dynamics).

Predicted word-level semantic change scores are compared against gold
change scores inside each language using Spearman's rank correlation
coefficient (rho), then macro-averaged across languages. A language needs
at least two matched words to compute a rank correlation.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from semeval_dwsi.data.load import normalize_language
from semeval_dwsi.data.schema import Assignment, Usage
from semeval_dwsi.dynamics.change import WordChange

MIN_WORDS_FOR_SPEARMAN = 2
OFFICIAL_MIN_INSTANCES = 10


@dataclass(frozen=True)
class LanguageDynamicsScore:
    """Spearman correlation between predicted and gold rankings for one language."""

    language: str
    spearman_rho: float
    p_value: float | None
    n_words: int


@dataclass(frozen=True)
class DynamicsScoreReport:
    """Per-language Spearman correlations and skipped languages."""

    languages: tuple[LanguageDynamicsScore, ...]
    per_language: dict[str, float]
    skipped_languages: tuple[str, ...]


def spearman_correlation(
    gold_scores: Sequence[float], predicted_scores: Sequence[float]
) -> tuple[float, float | None]:
    """
    Compute Spearman's rank correlation coefficient and two-sided p-value.

    Inputs:
        gold_scores: Gold semantic change scores for the matched words.
        predicted_scores: Predicted scores in the same word order.

    Outputs:
        (rho, p_value). When either vector is constant (zero variance),
        returns (0.0, None) rather than NaN so grid search stays finite.

    Raises:
        ValueError: Input lengths differ or fewer than two words are provided.
    """
    if len(gold_scores) != len(predicted_scores):
        raise ValueError("Gold and predicted score sequences must have the same length.")
    if len(gold_scores) < MIN_WORDS_FOR_SPEARMAN:
        raise ValueError("Spearman correlation requires at least two words.")
    if len(set(gold_scores)) < 2 or len(set(predicted_scores)) < 2:
        return 0.0, None
    result = spearmanr(gold_scores, predicted_scores)
    rho = float(result.statistic)
    p_value = float(result.pvalue)
    if math.isnan(rho):
        return 0.0, None
    return rho, (None if math.isnan(p_value) else p_value)


def score_dynamics(
    gold_changes: Sequence[WordChange], predicted_changes: Sequence[WordChange]
) -> DynamicsScoreReport:
    """
    Evaluate predicted word change scores against gold change scores per language.

    Inputs:
        gold_changes: Gold WordChange records.
        predicted_changes: Predicted WordChange records, matched on
            (language, target.casefold()).

    Outputs:
        DynamicsScoreReport with per-language Spearman rho values and any
        languages skipped for having fewer than two matched words.
    """
    gold_by_lang: dict[str, dict[str, float]] = {}
    for entry in gold_changes:
        gold_by_lang.setdefault(entry.language, {})[entry.target.casefold()] = (
            entry.change_score
        )
    pred_by_lang: dict[str, dict[str, float]] = {}
    for entry in predicted_changes:
        pred_by_lang.setdefault(entry.language, {})[entry.target.casefold()] = (
            entry.change_score
        )

    scored: list[LanguageDynamicsScore] = []
    skipped: list[str] = []
    for language in sorted(gold_by_lang.keys()):
        gold_map = gold_by_lang[language]
        pred_map = pred_by_lang.get(language, {})
        common = sorted(set(gold_map.keys()) & set(pred_map.keys()))
        if len(common) < MIN_WORDS_FOR_SPEARMAN:
            skipped.append(language)
            continue
        gold_vec = [gold_map[key] for key in common]
        pred_vec = [pred_map[key] for key in common]
        rho, p_value = spearman_correlation(gold_vec, pred_vec)
        scored.append(
            LanguageDynamicsScore(
                language=language,
                spearman_rho=rho,
                p_value=p_value,
                n_words=len(common),
            )
        )
    return DynamicsScoreReport(
        languages=tuple(scored),
        per_language={item.language: item.spearman_rho for item in scored},
        skipped_languages=tuple(skipped),
    )


def dynamics_selection_score(report: DynamicsScoreReport) -> float:
    """
    Macro-average Spearman rho across all scored languages.

    Inputs:
        report: Output of score_dynamics.

    Outputs:
        Unweighted mean Spearman rho across scored languages.

    Raises:
        ValueError: No language had at least two matched words.
    """
    if not report.per_language:
        raise ValueError("No language had enough matched words to score Subtask 1b.")
    return sum(report.per_language.values()) / len(report.per_language)


def format_dynamics_report(report: DynamicsScoreReport) -> str:
    """
    Render a Subtask 1b score report as a tab-separated table.

    Inputs:
        report: Output of score_dynamics.

    Outputs:
        Multiline TSV string with per-language Spearman rho, p-value, and
        word count, plus macro average when at least one language scored.
    """
    lines = ["language\tspearman_rho\tp_value\tn_words"]
    for item in report.languages:
        p_text = f"{item.p_value:.4g}" if item.p_value is not None else "na"
        lines.append(
            f"{item.language}\t{item.spearman_rho:.4f}\t{p_text}\t{item.n_words}"
        )
    if report.per_language:
        lines.append("")
        lines.append(f"macro\tspearman_rho\t{dynamics_selection_score(report):.4f}")
    if report.skipped_languages:
        lines.append("skipped\t" + ", ".join(report.skipped_languages))
    return "\n".join(lines)


def load_gold_change_scores(
    path: Path | str, default_language: str | None = None
) -> list[WordChange]:
    """
    Read precomputed gold change scores from a TSV/CSV file.

    Inputs:
        path: Table with columns (language, target/lemma/word, change_score/score/jsd).
            The language column may be omitted when default_language is set.
        default_language: Fallback language code when no language column exists.

    Outputs:
        WordChange records with change_score populated for Spearman scoring.
    """
    file_path = Path(path)
    delimiter = "," if file_path.suffix.lower() == ".csv" else "\t"
    changes: list[WordChange] = []
    with file_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"{file_path} has no header.")
        for line_number, row in enumerate(reader, start=2):
            lowered = {
                str(k).strip().lower(): (v.strip() if isinstance(v, str) else v)
                for k, v in row.items()
                if k is not None
            }
            target = (
                lowered.get("target")
                or lowered.get("lemma")
                or lowered.get("word")
                or lowered.get("target_word")
            )
            if not target:
                raise ValueError(f"{file_path}:{line_number}: missing target column.")
            raw_score = (
                lowered.get("change_score")
                or lowered.get("score")
                or lowered.get("jsd")
                or lowered.get("change")
            )
            if raw_score is None or raw_score == "":
                raise ValueError(f"{file_path}:{line_number}: missing change_score column.")
            raw_lang = lowered.get("language") or lowered.get("lang") or default_language
            if not raw_lang:
                raise ValueError(
                    f"{file_path}:{line_number}: missing language column and no default_language."
                )
            changes.append(
                WordChange(
                    language=normalize_language(str(raw_lang)),
                    target=str(target),
                    change_score=float(raw_score),
                    period_jsds=(),
                    n_usages=0,
                    n_senses=0,
                    n_active_periods=0,
                )
            )
    if not changes:
        raise ValueError(f"{file_path} contains no gold change score rows.")
    return changes


def _official_period_sort_key(period_label: str) -> tuple[float, str]:
    """Match official evaluation_utils.period_sort_key (first 4-digit year)."""
    match = re.search(r"\d{4}", period_label)
    if match is None:
        return math.inf, period_label
    return int(match.group()), period_label


def _official_jsd_pairs(
    counts: dict[str, dict[str, Counter]],
) -> dict[tuple[str, str, str], float]:
    """
    Compute consecutive active-period Jensen-Shannon distances matching
    ChangeIsKey/semeval2027-task3 evaluation_utils.calculate_JSD_distances.
    """
    results: dict[tuple[str, str, str], float] = {}
    for word in sorted(counts):
        period_counts = counts[word]
        ordered = sorted(period_counts, key=_official_period_sort_key)
        if len(ordered) < 2:
            continue
        for prev_p, curr_p in zip(ordered, ordered[1:]):
            prev_c = period_counts[prev_p]
            curr_c = period_counts[curr_p]
            labels = sorted(set(prev_c) | set(curr_c))
            prev_total = sum(prev_c.values())
            curr_total = sum(curr_c.values())
            if prev_total <= 0 or curr_total <= 0:
                continue
            prev_dist = [prev_c.get(lbl, 0.0) / prev_total for lbl in labels]
            curr_dist = [curr_c.get(lbl, 0.0) / curr_total for lbl in labels]
            results[(word, prev_p, curr_p)] = float(
                jensenshannon(prev_dist, curr_dist, base=2.0)
            )
    return results


def score_dynamics_official(
    usages: Sequence[Usage],
    assignments: Sequence[Assignment],
    *,
    min_instances: int = OFFICIAL_MIN_INSTANCES,
) -> DynamicsScoreReport:
    """
    Evaluate Subtask 1b using the exact official SemEval-2027 Task 3 metric.

    Matches ChangeIsKey/semeval2027-task3 evaluation.py:
      - Fractional counts (1 / len(labels)) per (word, period_label)
      - Unsmoothed distributions on consecutive active periods per word
      - Jensen-Shannon distance (sqrt(JSD), base=2.0) via scipy jensenshannon
      - Filter pairs where both gold periods have >= min_instances (default 10)
      - Spearman's rho across all qualifying (word, period1, period2) pairs
        within each language.

    Inputs:
        usages: Usage records with gold_senses and grouping (period_label).
        assignments: Predicted Track 1a assignments matched by usage_id.
        min_instances: Minimum gold usage count in both periods (default 10).

    Outputs:
        DynamicsScoreReport where n_words stores the number of evaluated
        (word, period1, period2) pairs per language.
    """
    pred_by_id = {item.usage_id: item.senses for item in assignments}
    gold_by_lang: dict[str, dict[str, dict[str, Counter]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(Counter))
    )
    pred_by_lang: dict[str, dict[str, dict[str, Counter]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(Counter))
    )

    for usage in usages:
        if not usage.gold_senses or usage.usage_id not in pred_by_id:
            continue
        period = usage.grouping if usage.grouping is not None else str(usage.year)
        word = usage.target
        g_weight = 1.0 / len(usage.gold_senses)
        for sense in usage.gold_senses:
            gold_by_lang[usage.language][word][period][sense] += g_weight
        p_senses = pred_by_id[usage.usage_id]
        p_weight = 1.0 / len(p_senses)
        for sense in p_senses:
            pred_by_lang[usage.language][word][period][sense] += p_weight

    scored: list[LanguageDynamicsScore] = []
    skipped: list[str] = []
    for language in sorted(gold_by_lang):
        g_counts = gold_by_lang[language]
        p_counts = pred_by_lang[language]
        g_jsds = _official_jsd_pairs(g_counts)
        p_jsds = _official_jsd_pairs(p_counts)

        gold_vec: list[float] = []
        pred_vec: list[float] = []
        for key, g_val in g_jsds.items():
            word, p1, p2 = key
            n1 = sum(g_counts[word][p1].values())
            n2 = sum(g_counts[word][p2].values())
            if n1 < min_instances or n2 < min_instances:
                continue
            if key not in p_jsds:
                continue
            gold_vec.append(g_val)
            pred_vec.append(p_jsds[key])

        if len(gold_vec) < MIN_WORDS_FOR_SPEARMAN:
            skipped.append(language)
            continue
        rho, p_val = spearman_correlation(gold_vec, pred_vec)
        scored.append(
            LanguageDynamicsScore(
                language=language,
                spearman_rho=rho,
                p_value=p_val,
                n_words=len(gold_vec),
            )
        )

    return DynamicsScoreReport(
        languages=tuple(scored),
        per_language={item.language: item.spearman_rho for item in scored},
        skipped_languages=tuple(skipped),
    )
