"""
BCubed precision, recall, and F1 for Subtask 1a.

The implementation is the overlapping-cluster form of BCubed. Hard
one-label assignments are the special case in which every label set has
size one. Sense id strings are compared only inside the gold side and
only inside the predicted side, so a gold label "animal" matches a
predicted label "1" when the usages are grouped the same way.

Scores are macro-averaged over target words inside each language. A word
with fewer than two labeled usages is reported but excluded, because a
single labeled usage has BCubed F1 of 1 for any prediction.
"""

from __future__ import annotations

from dataclasses import dataclass


MIN_LABELED_USAGES = 2


@dataclass(frozen=True)
class WordScore:
    """BCubed figures for one target word in one language."""

    language: str
    target: str
    precision: float
    recall: float
    f1: float
    n_usages: int


@dataclass(frozen=True)
class LabeledWord:
    """Gold and predicted sense sets for the labeled usages of one word."""

    language: str
    target: str
    gold: tuple[tuple[str, ...], ...]
    predicted: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class ScoreReport:
    """Per-word scores and the per-language macro average."""

    words: tuple[WordScore, ...]
    per_language: dict[str, float]
    skipped_words: tuple[str, ...]


def bcubed_scores(
    gold: list[tuple[str, ...]] | tuple[tuple[str, ...], ...],
    predicted: list[tuple[str, ...]] | tuple[tuple[str, ...], ...],
) -> tuple[float, float, float]:
    """
    Compute BCubed precision, recall, and F1 for one word.

    Inputs:
        gold: Sense-id tuple for each labeled usage.
        predicted: Sense-id tuple for the same usages, in the same order.

    Outputs:
        Precision, recall, and their harmonic mean. All three are in
        [0, 1]. Identical groupings score 1 even when the id strings differ.

    Raises:
        ValueError: The two lists differ in length, or a usage has an
            empty sense set.
    """
    gold_sets = [set(labels) for labels in gold]
    predicted_sets = [set(labels) for labels in predicted]
    if len(gold_sets) != len(predicted_sets):
        raise ValueError("Gold and predicted label lists must have the same length.")
    if not gold_sets:
        raise ValueError("BCubed needs at least one usage.")
    for index, (gold_set, predicted_set) in enumerate(zip(gold_sets, predicted_sets)):
        if not gold_set or not predicted_set:
            raise ValueError(f"Usage at position {index} has an empty sense set.")

    precisions = []
    recalls = []
    for index, gold_set in enumerate(gold_sets):
        predicted_set = predicted_sets[index]
        # Cluster-mates share at least one predicted id, including the item itself.
        cluster_mates = [
            other
            for other, other_predicted in enumerate(predicted_sets)
            if predicted_set & other_predicted
        ]
        # Category-mates share at least one gold id, including the item itself.
        category_mates = [
            other
            for other, other_gold in enumerate(gold_sets)
            if gold_set & other_gold
        ]
        precisions.append(_relation_average(index, cluster_mates, gold_sets, predicted_sets, divide_by="predicted"))
        recalls.append(_relation_average(index, category_mates, gold_sets, predicted_sets, divide_by="gold"))
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    if precision + recall == 0.0:
        return precision, recall, 0.0
    f1 = 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def score_words(words: list[LabeledWord] | tuple[LabeledWord, ...]) -> ScoreReport:
    """
    Macro-average BCubed F1 inside each language.

    Inputs:
        words: One labeled word per inventory. Each word carries gold and
            predicted sense tuples for the same usage order.

    Outputs:
        Per-word scores, the unweighted mean F1 of the scored words in
        each language, and the display names of words that had too few
        labeled usages to score.
    """
    scored: list[WordScore] = []
    skipped: list[str] = []
    for word in words:
        if len(word.gold) < MIN_LABELED_USAGES:
            skipped.append(f"{word.language}/{word.target}")
            continue
        precision, recall, f1 = bcubed_scores(word.gold, word.predicted)
        scored.append(
            WordScore(
                language=word.language,
                target=word.target,
                precision=precision,
                recall=recall,
                f1=f1,
                n_usages=len(word.gold),
            )
        )
    return ScoreReport(
        words=tuple(scored),
        per_language=_macro_by_language(scored),
        skipped_words=tuple(skipped),
    )


def selection_score(report: ScoreReport) -> float:
    """
    Reduce a report to the number used to choose a distance threshold.

    Inputs:
        report: Scores for one clustering of the development usages.

    Outputs:
        The unweighted mean of the per-language macro F1 values. With one
        development language this is that language's macro F1.

    Raises:
        ValueError: No language had enough labeled words to score.
    """
    if not report.per_language:
        raise ValueError("No word had enough labeled usages to score.")
    return sum(report.per_language.values()) / len(report.per_language)


def format_score_report(report: ScoreReport) -> str:
    """
    Render a score report as a tab-separated table.

    Inputs:
        report: Output of score_words.

    Outputs:
        A multiline string with one row per scored word and a macro row
        per language.
    """
    lines = ["language\ttarget\tprecision\trecall\tf1\tn"]
    for word in report.words:
        lines.append(
            f"{word.language}\t{word.target}\t{word.precision:.4f}\t"
            f"{word.recall:.4f}\t{word.f1:.4f}\t{word.n_usages}"
        )
    lines.append("")
    for language, score in report.per_language.items():
        lines.append(f"{language}\tmacro_f1\t{score:.4f}")
    if report.skipped_words:
        lines.append("skipped\t" + ", ".join(report.skipped_words))
    return "\n".join(lines)


def _relation_average(
    item: int,
    mates: list[int],
    gold_sets: list[set[str]],
    predicted_sets: list[set[str]],
    divide_by: str,
) -> float:
    """
    Average the overlapping BCubed correctness of one item.

    Inputs:
        item: Index of the usage being scored.
        mates: Usage indices that share a gold label or a predicted label
            with the item, including the item itself.
        gold_sets: Gold sense sets for every usage of the word.
        predicted_sets: Predicted sense sets in the same order.
        divide_by: "predicted" divides by the size of the shared predicted
            ids. "gold" divides by the size of the shared gold ids.

    Outputs:
        The item's precision when divide_by is "predicted", or its recall
        when divide_by is "gold".
    """
    total = 0.0
    for other in mates:
        shared_gold = len(gold_sets[item] & gold_sets[other])
        shared_predicted = len(predicted_sets[item] & predicted_sets[other])
        shared = min(shared_gold, shared_predicted)
        denominator = shared_predicted if divide_by == "predicted" else shared_gold
        total += shared / denominator
    return total / len(mates)


def _macro_by_language(words: list[WordScore]) -> dict[str, float]:
    """
    Average word F1 inside each language.

    Inputs:
        words: Scored words. The average is unweighted, so a frequent
            target does not count more than a rare one.

    Outputs:
        Language code to macro F1, in language-code order.
    """
    totals: dict[str, list[float]] = {}
    for word in words:
        totals.setdefault(word.language, []).append(word.f1)
    return {
        language: sum(values) / len(values)
        for language, values in sorted(totals.items())
    }
