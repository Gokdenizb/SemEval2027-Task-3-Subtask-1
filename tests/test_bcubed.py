"""
Tests for overlapping BCubed on hard and multi-label assignments.
"""

from __future__ import annotations

import pytest

from semeval_dwsi.metrics.bcubed import (
    LabeledWord,
    bcubed_scores,
    score_words,
    selection_score,
)


def test_same_grouping_scores_one_when_ids_differ() -> None:
    """Sense id strings are arbitrary. Only the grouping is scored."""
    gold = [("animal",), ("animal",), ("device",), ("device",)]
    predicted = [("1",), ("1",), ("2",), ("2",)]
    precision, recall, f1 = bcubed_scores(gold, predicted)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)
    assert f1 == pytest.approx(1.0)


def test_one_predicted_cluster_against_two_gold_senses() -> None:
    """Merging two equal gold senses gives precision 1/2 and recall 1."""
    gold = [("a",), ("a",), ("b",), ("b",)]
    predicted = [("1",), ("1",), ("1",), ("1",)]
    _precision, _recall, f1 = bcubed_scores(gold, predicted)
    assert f1 == pytest.approx(2.0 / 3.0)


def test_multi_label_grouping_ignores_id_names_and_order() -> None:
    """Two senses on one usage match when the co-membership is the same."""
    gold = [("1",), ("1", "2"), ("2",)]
    predicted = [("a",), ("b", "a"), ("b",)]
    assert bcubed_scores(gold, predicted)[2] == pytest.approx(1.0)
    swapped = [("b", "a"), ("a", "b")]
    assert bcubed_scores(swapped, [("2", "1"), ("1", "2")])[2] == pytest.approx(1.0)


def test_language_macro_skips_a_word_with_one_label() -> None:
    """A single labeled usage would score 1 for every prediction."""
    words = [
        LabeledWord("en", "mouse", (("a",), ("a",), ("b",), ("b",)), (("1",), ("1",), ("2",), ("2",))),
        LabeledWord("en", "bank", (("a",), ("b",)), (("1",), ("1",))),
        LabeledWord("sv", "mus", (("a",),), (("1",),)),
        LabeledWord("sv", "bank", (("a",), ("a",)), (("9",), ("9",))),
    ]
    report = score_words(words)
    assert report.per_language["en"] == pytest.approx((1.0 + (2.0 / 3.0)) / 2.0)
    assert report.per_language["sv"] == pytest.approx(1.0)
    assert "sv/mus" in report.skipped_words
    assert selection_score(report) == pytest.approx(
        (report.per_language["en"] + report.per_language["sv"]) / 2.0
    )
