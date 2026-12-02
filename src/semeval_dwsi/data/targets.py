"""
Locate the target word in a sentence and in a token window.

The encoder needs the subwords that cover the target. Clustering never
sees this module: it receives vectors that were pooled from those
subwords. Offsets are Unicode code points in the Python sentence, and
the end offset is exclusive, matching a slice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from semeval_dwsi.data.schema import Usage


class TargetSpanError(ValueError):
    """The target word could not be placed inside its sentence."""

    def __init__(self, message: str, usage_id: str | None = None) -> None:
        """
        Build an alignment error.

        Inputs:
            message: What failed.
            usage_id: Row id, when the failure belongs to one usage.

        Outputs:
            An exception whose text starts with the usage id when one
            was provided.
        """
        self.usage_id = usage_id
        if usage_id:
            message = f"{usage_id}: {message}"
        super().__init__(message)


@dataclass(frozen=True)
class TokenWindow:
    """Token ids that fit the encoder, plus the positions of the target."""

    input_ids: tuple[int, ...]
    target_positions: tuple[int, ...]


def resolve_span(usage: Usage) -> tuple[int, int]:
    """
    Decide the character span of the target inside usage.sentence.

    Inputs:
        usage: A loaded usage. Character offsets win when both are set.
            Otherwise a whitespace token index is used. Otherwise the
            surface form of the target is searched.

    Outputs:
        Exclusive character offsets (start, end) into usage.sentence.

    Raises:
        TargetSpanError: The span is outside the sentence, the word is
            absent, or the word occurs more than once and no span was given.
    """
    if usage.char_start is not None and usage.char_end is not None:
        _validate_bounds(
            usage.sentence, usage.char_start, usage.char_end, usage.usage_id
        )
        return usage.char_start, usage.char_end
    if usage.target_token_index is not None:
        return span_from_whitespace_token(
            usage.sentence, usage.target_token_index, usage.usage_id
        )
    return find_surface_span(usage.sentence, usage.target, usage.usage_id)


def find_surface_span(
    sentence: str, target: str, usage_id: str
) -> tuple[int, int]:
    """
    Find one whole-word occurrence of the target.

    Inputs:
        sentence: Text that contains the usage.
        target: Surface form to search for. The match is case-sensitive
            first, then case-insensitive.
        usage_id: Row id used in the error text.

    Outputs:
        Exclusive character offsets of the single match.

    Raises:
        TargetSpanError: There is no whole-word match, or there are several.
    """
    if not target.strip():
        raise TargetSpanError("The target word is empty.", usage_id)
    matches = _whole_word_matches(sentence, target, ignore_case=False)
    if not matches:
        matches = _whole_word_matches(sentence, target, ignore_case=True)
    if not matches:
        raise TargetSpanError(
            f"The target {target!r} does not occur as a whole word.",
            usage_id,
        )
    if len(matches) > 1:
        rendered = ", ".join(f"{start}:{end}" for start, end in matches)
        raise TargetSpanError(
            f"The target {target!r} occurs {len(matches)} times ({rendered}). "
            "Supply char_start and char_end.",
            usage_id,
        )
    return matches[0]


def span_from_whitespace_token(
    sentence: str, token_index: int, usage_id: str
) -> tuple[int, int]:
    """
    Map a 0-based whitespace token index onto character offsets.

    Inputs:
        sentence: Text split on whitespace.
        token_index: Position among non-whitespace tokens, starting at 0.
        usage_id: Row id used in the error text.

    Outputs:
        Exclusive character offsets of that token.
    """
    spans = [(match.start(), match.end()) for match in re.finditer(r"\S+", sentence)]
    if token_index < 0 or token_index >= len(spans):
        raise TargetSpanError(
            f"Token index {token_index} is outside a sentence of {len(spans)} tokens.",
            usage_id,
        )
    return spans[token_index]


def tokens_overlapping_span(
    offsets: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    char_start: int,
    char_end: int,
) -> list[int]:
    """
    Find subwords that cover the target span.

    Inputs:
        offsets: Exclusive character offsets for each token, including
            boundary tokens. Empty offsets mark special tokens and are
            ignored.
        char_start: Inclusive start of the target.
        char_end: Exclusive end of the target.

    Outputs:
        Indices into offsets whose spans overlap the target.
    """
    if char_end <= char_start:
        raise ValueError("The target span is empty.")
    selected = []
    for index, (start, end) in enumerate(offsets):
        if start == end:
            continue
        # Half-open overlap: the subword and the target share a character.
        if start < char_end and end > char_start:
            selected.append(index)
    return selected


def select_window(
    input_ids: list[int] | tuple[int, ...],
    offsets: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    char_start: int,
    char_end: int,
    max_length: int,
) -> TokenWindow:
    """
    Keep a token window centered on the target.

    Inputs:
        input_ids: Token ids for the whole sentence, including boundary
            tokens at both ends.
        offsets: Character offsets parallel to input_ids.
        char_start: Inclusive target start in the sentence.
        char_end: Exclusive target end in the sentence.
        max_length: Maximum ids returned, including the two boundary tokens.

    Outputs:
        A TokenWindow whose target_positions index input_ids. A sentence
        that already fits is returned unchanged.
    """
    if max_length < 4:
        raise ValueError("max_length must leave room for the boundary tokens and the target.")
    ids = list(input_ids)
    if len(ids) < 2:
        raise ValueError("Token ids must include the boundary tokens.")
    if len(offsets) != len(ids):
        raise ValueError("Each token id needs an offset pair.")
    positions = tokens_overlapping_span(offsets, char_start, char_end)
    if not positions:
        raise ValueError(
            f"No subword overlaps the target span {char_start}:{char_end}."
        )
    if len(ids) <= max_length:
        return TokenWindow(tuple(ids), tuple(positions))

    budget = max_length - 2
    content_positions = [index for index in positions if 0 < index < len(ids) - 1]
    if not content_positions:
        raise ValueError("The target span landed on a boundary token.")
    if len(content_positions) > budget:
        # A target longer than the window keeps its leftmost subwords.
        content_positions = content_positions[:budget]
    left, right = _content_bounds(content_positions, budget, len(ids) - 1)
    covered = [index for index in content_positions if left <= index < right]
    if not covered:
        raise ValueError("The window dropped the target subwords.")
    window_ids = (ids[0], *ids[left:right], ids[-1])
    shifted = tuple(index - left + 1 for index in covered)
    return TokenWindow(window_ids, shifted)


def _whole_word_matches(
    sentence: str, target: str, ignore_case: bool
) -> list[tuple[int, int]]:
    """
    List whole-word matches of the target.

    Inputs:
        sentence: Text to search.
        target: Literal surface form. Regular-expression characters in
            the word are matched as characters.
        ignore_case: When true, case is ignored.

    Outputs:
        Exclusive character spans in left-to-right order.
    """
    flags = re.IGNORECASE if ignore_case else 0
    # The look-arounds keep the match on a Unicode word rather than a
    # substring of a longer word.
    pattern = re.compile(rf"(?<!\w){re.escape(target)}(?!\w)", flags)
    return [(match.start(), match.end()) for match in pattern.finditer(sentence)]


def _validate_bounds(sentence: str, start: int, end: int, usage_id: str) -> None:
    """
    Reject a character span that cannot slice the sentence.

    Inputs:
        sentence: Text the offsets refer to.
        start: Inclusive start.
        end: Exclusive end.
        usage_id: Row id used in the error text.

    Outputs:
        None. The function returns when the span is a non-empty slice
        of the sentence.
    """
    if not (0 <= start < end <= len(sentence)):
        raise TargetSpanError(
            f"Character span {start}:{end} is outside a sentence of length {len(sentence)}.",
            usage_id,
        )


def _content_bounds(
    target_positions: list[int], budget: int, content_end: int
) -> tuple[int, int]:
    """
    Choose the content slice that contains the target.

    Inputs:
        target_positions: Indices of target subwords in the full sequence.
        budget: How many content tokens the window can hold.
        content_end: Exclusive end of the content region. This is the
            index of the final boundary token.

    Outputs:
        left and right content indices. The slice length is at most
        budget, and it contains the target positions that fit.
    """
    needed_left = target_positions[0]
    needed_right = target_positions[-1] + 1
    span = needed_right - needed_left
    if span >= budget:
        return needed_left, needed_left + budget
    extra = budget - span
    left = needed_left - extra // 2
    right = left + budget
    if left < 1:
        right += 1 - left
        left = 1
    if right > content_end:
        left = max(1, left - (right - content_end))
        right = content_end
    if left > needed_left:
        left = needed_left
        right = min(content_end, left + budget)
    if right < needed_right:
        right = needed_right
        left = max(1, right - budget)
    return left, right
