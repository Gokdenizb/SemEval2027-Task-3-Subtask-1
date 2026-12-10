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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from scipy.stats import spearmanr

from semeval_dwsi.data.load import normalize_language
from semeval_dwsi.dynamics.change import WordChange

MIN_WORDS_FOR_SPEARMAN = 2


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
