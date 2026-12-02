"""
Tests for target spans and the token window around the target.
"""

from __future__ import annotations

import pytest

from semeval_dwsi.data.schema import Usage
from semeval_dwsi.data.targets import (
    TargetSpanError,
    resolve_span,
    select_window,
    tokens_overlapping_span,
)


def _usage(sentence: str, target: str = "mouse", **overrides: object) -> Usage:
    """
    Build a usage for alignment tests.

    Inputs:
        sentence: Text containing the target.
        target: Surface form.
        overrides: Optional span fields.

    Outputs:
        A Usage with a fixed id, language, and year.
    """
    values = {
        "usage_id": "u1",
        "language": "en",
        "target": target,
        "sentence": sentence,
        "year": 1900,
    }
    values.update(overrides)
    return Usage(**values)  # type: ignore[arg-type]


def test_unique_surface_form_is_found_case_insensitively() -> None:
    """One occurrence is enough when the file has no character offsets."""
    start, end = resolve_span(_usage("The Mouse ran."))
    assert "The Mouse ran."[start:end].casefold() == "mouse"


def test_repeated_target_requires_an_explicit_span() -> None:
    """A sentence that mentions the word twice cannot be guessed."""
    with pytest.raises(TargetSpanError, match="occurs 2 times"):
        resolve_span(_usage("The mouse saw another mouse."))


def test_explicit_span_selects_one_of_several_mentions() -> None:
    """Character offsets win over a surface search."""
    sentence = "The mouse saw another mouse."
    start, end = resolve_span(_usage(sentence, char_start=4, char_end=9))
    assert sentence[start:end] == "mouse"
    assert start == 4


def test_whitespace_token_index_is_zero_based() -> None:
    """Token index 1 is the second non-whitespace token."""
    start, end = resolve_span(
        _usage("The mouse ran.", target_token_index=1, target="ignored")
    )
    assert "The mouse ran."[start:end] == "mouse"


def test_empty_offsets_are_not_treated_as_the_target() -> None:
    """Boundary tokens with an empty offset are skipped."""
    offsets = [(0, 0), (0, 3), (4, 9), (10, 13), (0, 0)]
    assert tokens_overlapping_span(offsets, 4, 9) == [2]


def test_long_sentence_window_keeps_the_target_token() -> None:
    """A window near the end of a long sentence still contains the target."""
    ids = [10, *range(100, 160), 11]
    offsets = [(0, 0), *[(index, index + 1) for index in range(60)], (0, 0)]
    window = select_window(ids, offsets, 58, 59, max_length=16)
    assert window.input_ids[0] == 10
    assert window.input_ids[-1] == 11
    assert len(window.input_ids) == 16
    assert window.input_ids[window.target_positions[0]] == 158


def test_short_sentence_is_not_rewritten() -> None:
    """A sentence inside the limit keeps its original token positions."""
    ids = [10, 20, 21, 11]
    offsets = [(0, 0), (0, 3), (4, 9), (0, 0)]
    window = select_window(ids, offsets, 4, 9, max_length=16)
    assert window.input_ids == tuple(ids)
    assert window.target_positions == (2,)
