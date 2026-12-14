"""
Run Subtask 1a from usages and vectors to sense assignments.

Encoding stays behind a local import so tests and cache-only runs do not
load torch. The year of a usage is not passed to induce_word. It is kept
on the Usage record because the source files contain it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from semeval_dwsi.clustering.word import induce_word
from semeval_dwsi.config import (
    ClusteringSettings,
    DynamicsSettings,
    EncoderSettings,
    ProjectConfig,
)
from semeval_dwsi.data.load import attach_gold, load_usages
from semeval_dwsi.data.schema import Assignment, Usage
from semeval_dwsi.data.targets import TargetSpanError, resolve_span
from semeval_dwsi.dynamics.change import (
    WordChange,
    compute_gold_changes,
    compute_word_changes,
)
from semeval_dwsi.dynamics.periods import assign_periods
from semeval_dwsi.embeddings.cache import align_vectors, load_cache
from semeval_dwsi.metrics.bcubed import (
    LabeledWord,
    ScoreReport,
    score_words,
    selection_score,
)
from semeval_dwsi.metrics.dynamics import (
    DynamicsScoreReport,
    dynamics_selection_score,
    score_dynamics,
    score_dynamics_official,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ThresholdResult:
    """BCubed report (Track 1a) and optional Spearman report (Track 1b) for one cut."""

    threshold: float
    report: ScoreReport
    dynamics_report: DynamicsScoreReport | None = None


def prepare_usages(
    path: Path | str,
    default_language: str | None,
    gold_path: Path | str | None,
    skip_unaligned: bool,
) -> list[Usage]:
    """
    Load usages, join gold labels, and check target spans.

    Inputs:
        path: Usage file or directory.
        default_language: Language used when a row does not name one.
        gold_path: Optional adjudicated label file. None leaves gold empty.
        skip_unaligned: When false, one unaligned usage stops the run.
            When true, those usages are dropped and listed in the log.

    Outputs:
        Usages that have a resolved target span, in source order.
    """
    usages = load_usages(path, default_language=default_language)
    if gold_path is not None:
        usages = attach_gold(usages, gold_path)
    return require_alignment(usages, skip=skip_unaligned)


def require_alignment(usages: Sequence[Usage], skip: bool) -> list[Usage]:
    """
    Keep usages whose target can be located.

    Inputs:
        usages: Loaded records.
        skip: When false, the first collection of failures is raised.
            When true, those rows are removed.

    Outputs:
        The aligned subset. The result is the full input when every span
        resolves and skip is false.

    Raises:
        TargetSpanError: skip is false and at least one span failed, or
            every usage failed.
    """
    kept: list[Usage] = []
    problems: list[str] = []
    for usage in usages:
        try:
            resolve_span(usage)
        except TargetSpanError as exc:
            problems.append(str(exc))
        else:
            kept.append(usage)
    if problems and not skip:
        raise TargetSpanError("\n".join(problems))
    if not kept:
        raise TargetSpanError("No usage had an alignable target span.")
    if problems:
        logger.warning("Skipped %d usages that could not be aligned.", len(problems))
        for problem in problems:
            logger.warning("%s", problem)
    return kept


def load_vectors(
    usages: Sequence[Usage],
    encoder_settings: EncoderSettings,
    cache_path: Path | str | None,
) -> np.ndarray:
    """
    Return one embedding row per usage.

    Inputs:
        usages: Aligned records. Row order of the result follows this list.
        encoder_settings: Checkpoint, layer, and pooling. Used to refuse
            a cache built with different settings, and to build vectors
            when cache_path is None.
        cache_path: Existing .npz cache, or None to run the encoder.

    Outputs:
        Float64 matrix of shape (n, d).
    """
    if cache_path is not None:
        usage_ids, vectors = load_cache(cache_path, encoder_settings.signature())
        return align_vectors(list(usages), usage_ids, vectors)
    # Imported here so a cache-only scoring run does not import torch.
    from semeval_dwsi.embeddings.encoder import TargetEncoder

    # TargetEncoder.encode reads sentences and target spans. Its output
    # matrix is parallel to usages.
    encoded = TargetEncoder(encoder_settings).encode(list(usages))
    return np.asarray(encoded, dtype=np.float64)


def induce_assignments(
    usages: Sequence[Usage],
    vectors: np.ndarray,
    clustering: ClusteringSettings,
) -> list[Assignment]:
    """
    Induce senses independently for each target word.

    Inputs:
        usages: Records parallel to vectors. Words are grouped by language
            and case-folded target. The year is not read.
        vectors: Embedding matrix of shape (n, d).
        clustering: Distance cut and related limits.

    Outputs:
        One Assignment per usage, in the input order. Sense ids restart
        at "1" inside each word.
    """
    matrix = np.asarray(vectors)
    if matrix.ndim != 2 or matrix.shape[0] != len(usages):
        raise ValueError(
            f"Received {len(usages)} usages and vector shape {tuple(matrix.shape)}."
        )
    senses: list[tuple[str, ...] | None] = [None] * len(usages)
    for indices in group_indices(usages):
        subset = matrix[np.asarray(indices, dtype=int)]
        # induce_word returns one sense tuple per row of this word, in
        # the same order as indices.
        labeled = induce_word(subset, clustering)
        if len(labeled) != len(indices):
            raise ValueError("Sense induction returned the wrong number of rows.")
        for position, sense in zip(indices, labeled):
            senses[position] = sense
    assignments: list[Assignment] = []
    for usage, sense in zip(usages, senses):
        if sense is None:
            raise ValueError(f"No sense was assigned to {usage.usage_id}.")
        assignments.append(
            Assignment(
                usage_id=usage.usage_id,
                language=usage.language,
                target=usage.target,
                senses=sense,
            )
        )
    return assignments


def group_indices(usages: Sequence[Usage]) -> list[list[int]]:
    """
    Group row positions that share a sense inventory.

    Inputs:
        usages: Records in file order.

    Outputs:
        Lists of positions. Each list is one language and case-folded
        target, in order of first appearance, and the positions inside a
        list keep their relative order.
    """
    grouped: dict[tuple[str, str], list[int]] = {}
    order: list[tuple[str, str]] = []
    for index, usage in enumerate(usages):
        key = usage.group_key()
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(index)
    return [grouped[key] for key in order]


def score_assignments(
    usages: Sequence[Usage], assignments: Sequence[Assignment]
) -> ScoreReport:
    """
    Score induced senses against gold labels.

    Inputs:
        usages: Records with gold_senses filled for the labeled rows.
        assignments: Predictions for those records. Ids are joined on
            usage_id, not on position.

    Outputs:
        A ScoreReport. Unlabeled usages are omitted from the metric.
        They still affected the cluster cut when they were present in
        induce_assignments.
    """
    return score_words(labeled_words(usages, assignments))


def labeled_words(
    usages: Sequence[Usage], assignments: Sequence[Assignment]
) -> list[LabeledWord]:
    """
    Pair gold and predicted senses for each word that has gold labels.

    Inputs:
        usages: Source records.
        assignments: Predictions whose usage ids cover the source records.

    Outputs:
        One LabeledWord per word that has at least one gold label. The
        gold and predicted tuples include only the labeled usages, in
        source order.
    """
    by_id = {item.usage_id: item for item in assignments}
    if len(by_id) != len(assignments):
        raise ValueError("Assignment usage ids must be unique.")
    missing = [usage.usage_id for usage in usages if usage.usage_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Missing assignments for {len(missing)} usages, including {preview}.")
    grouped: dict[tuple[str, str], list[Usage]] = {}
    order: list[tuple[str, str]] = []
    for usage in usages:
        key = usage.group_key()
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(usage)
    words: list[LabeledWord] = []
    for key in order:
        members = [usage for usage in grouped[key] if usage.gold_senses]
        if not members:
            continue
        target = grouped[key][0].target
        gold = tuple(usage.gold_senses for usage in members if usage.gold_senses)
        predicted = tuple(by_id[usage.usage_id].senses for usage in members)
        words.append(LabeledWord(key[0], target, gold, predicted))
    return words


def grid_search(
    usages: Sequence[Usage],
    vectors: np.ndarray,
    clustering: ClusteringSettings,
    thresholds: Sequence[float],
    dynamics_settings: DynamicsSettings | None = None,
    gold_changes: Sequence[WordChange] | None = None,
) -> list[ThresholdResult]:
    """
    Score several distance thresholds on the same vectors.

    Inputs:
        usages: Labeled development usages.
        vectors: Embeddings parallel to usages.
        clustering: Settings copied for each threshold.
        thresholds: Cosine-distance cuts to try.
        dynamics_settings: Optional Subtask 1b settings. When provided,
            each threshold also receives a Spearman dynamics_report.
        gold_changes: Optional precomputed gold change scores. When omitted
            and dynamics_settings is set, gold change scores are derived
            from Usage.gold_senses using the same period bins.

    Outputs:
        One ThresholdResult per cut, in the given order.
    """
    periods = (
        assign_periods(usages, dynamics_settings)
        if dynamics_settings is not None
        else None
    )
    resolved_gold = (
        list(gold_changes)
        if gold_changes is not None
        else (
            compute_gold_changes(usages, dynamics_settings, language_periods=periods)
            if dynamics_settings is not None
            else None
        )
    )
    results = []
    for threshold in thresholds:
        tuned = clustering.with_threshold(float(threshold))
        assignments = induce_assignments(usages, vectors, tuned)
        dyn_report: DynamicsScoreReport | None = None
        if dynamics_settings is not None:
            if gold_changes is not None:
                predicted_changes = compute_word_changes(
                    usages, assignments, dynamics_settings, language_periods=periods
                )
                dyn_report = score_dynamics(gold_changes, predicted_changes)
            else:
                dyn_report = score_dynamics_official(usages, assignments)
                if not dyn_report.per_language and resolved_gold is not None:
                    predicted_changes = compute_word_changes(
                        usages, assignments, dynamics_settings, language_periods=periods
                    )
                    dyn_report = score_dynamics(resolved_gold, predicted_changes)
        results.append(
            ThresholdResult(
                threshold=float(threshold),
                report=score_assignments(usages, assignments),
                dynamics_report=dyn_report,
            )
        )
    return results


def best_threshold(
    results: Sequence[ThresholdResult],
    *,
    select_by: str = "f1",
) -> ThresholdResult:
    """
    Choose the distance cut maximizing the selected development objective.

    Inputs:
        results: Outputs of grid_search. Each report must be scorable.
        select_by: "f1" (Track 1a BCubed F1), "spearman" (Track 1b Spearman
            rho), or "joint" (0.5 * F1 + 0.5 * rho).

    Outputs:
        The result with the highest objective value. Equal scores keep
        the larger distance threshold (coarser inventory).
    """
    if select_by not in {"f1", "spearman", "joint"}:
        raise ValueError("select_by must be 'f1', 'spearman', or 'joint'.")

    def _objective(result: ThresholdResult) -> tuple[float, float]:
        f1 = selection_score(result.report)
        rho = (
            dynamics_selection_score(result.dynamics_report)
            if (result.dynamics_report and result.dynamics_report.per_language)
            else 0.0
        )
        if select_by == "f1":
            primary = f1
        elif select_by == "spearman":
            primary = rho
        else:
            primary = 0.5 * (f1 + rho)
        return (primary, result.threshold)

    return max(results, key=_objective)


def auto_thresholds(
    usages: Sequence[Usage],
    vectors: np.ndarray,
    clustering: ClusteringSettings,
) -> list[float]:
    """
    Propose distance cuts from the pairwise distances of the data.

    Inputs:
        usages: Records parallel to vectors. Gold labels are not read.
        vectors: Embedding matrix.
        clustering: Supplies the centering flag used to prepare vectors.
            The stored distance threshold is not used.

    Outputs:
        Up to eight positive thresholds: the mean, across words, of the
        10th through 80th percentiles of pairwise cosine distance. A word
        with fewer than two usages is skipped.
    """
    from semeval_dwsi.clustering.geometry import cosine_distance_matrix, prepare_vectors

    percentiles = (10, 20, 30, 40, 50, 60, 70, 80)
    collected = []
    for indices in group_indices(usages):
        if len(indices) < 2:
            continue
        subset = np.asarray(vectors)[np.asarray(indices, dtype=int)]
        prepared = prepare_vectors(subset, center=clustering.centering)
        distance = cosine_distance_matrix(prepared)
        # triu_indices selects each unordered pair once.
        upper = distance[np.triu_indices(distance.shape[0], k=1)]
        # percentile summarizes that word's distance scale.
        collected.append(np.percentile(upper, percentiles))
    if not collected:
        raise ValueError("Need at least one word with two usages to propose thresholds.")
    means = np.mean(np.vstack(collected), axis=0)
    values: list[float] = []
    for value in means.tolist():
        rounded = round(float(value), 6)
        if rounded > 0.0 and rounded not in values:
            values.append(rounded)
    if not values:
        values.append(clustering.distance_threshold)
    return values


def run_prediction(config: ProjectConfig, usages: Sequence[Usage], vectors: np.ndarray) -> list[Assignment]:
    """
    Induce senses for a prepared matrix.

    Inputs:
        config: Provides the clustering settings.
        usages: Aligned records parallel to vectors.
        vectors: Target-word embeddings.

    Outputs:
        Assignments in usage order.
    """
    return induce_assignments(usages, vectors, config.clustering)


def assignments_from_submission(
    usages: Sequence[Usage],
    rows: Sequence[tuple[str, tuple[str, ...]]],
) -> list[Assignment]:
    """
    Join Subtask 1a submission rows onto loaded usages.

    Inputs:
        usages: Loaded Usage records providing language and target.
        rows: Pairs of (usage_id, senses) returned by read_submission.

    Outputs:
        One Assignment per usage, in usage order.

    Raises:
        ValueError: Duplicate ids in rows or missing usage ids.
    """
    by_id: dict[str, tuple[str, ...]] = {}
    for usage_id, senses in rows:
        if usage_id in by_id:
            raise ValueError(f"Duplicate usage_id in assignments file: {usage_id}.")
        by_id[usage_id] = senses
    missing = [usage.usage_id for usage in usages if usage.usage_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"Assignments file is missing {len(missing)} usages, including {preview}."
        )
    return [
        Assignment(
            usage_id=usage.usage_id,
            language=usage.language,
            target=usage.target,
            senses=by_id[usage.usage_id],
        )
        for usage in usages
    ]


def predict_dynamics(
    config: ProjectConfig,
    usages: Sequence[Usage],
    assignments: Sequence[Assignment],
) -> list[WordChange]:
    """
    Compute Subtask 1b word change scores from usages and Track 1a assignments.

    Inputs:
        config: Provides the dynamics settings.
        usages: Usage records with years (or grouping labels).
        assignments: Sense assignments covering usages.

    Outputs:
        WordChange records in first-seen word order.
    """
    return compute_word_changes(usages, assignments, config.dynamics)


def evaluate_dynamics(
    config: ProjectConfig,
    usages: Sequence[Usage],
    assignments: Sequence[Assignment],
    gold_changes: Sequence[WordChange] | None = None,
) -> DynamicsScoreReport:
    """
    Evaluate Subtask 1b predictions against gold senses or gold change scores.

    Inputs:
        config: Provides the dynamics settings.
        usages: Usage records (with gold_senses when gold_changes is None).
        assignments: Predicted Track 1a sense assignments.
        gold_changes: Optional precomputed gold WordChange records.

    Outputs:
        DynamicsScoreReport with per-language Spearman correlations.
    """
    periods = assign_periods(usages, config.dynamics)
    resolved_gold = (
        list(gold_changes)
        if gold_changes is not None
        else compute_gold_changes(usages, config.dynamics, language_periods=periods)
    )
    predicted = compute_word_changes(
        usages, assignments, config.dynamics, language_periods=periods
    )
    return score_dynamics(resolved_gold, predicted)
