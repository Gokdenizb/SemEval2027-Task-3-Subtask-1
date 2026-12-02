"""
Records passed between the loader, the encoder, and the clusterer.

A Usage is the only view of a source row that the rest of the pipeline
sees. An Assignment is the Subtask 1a prediction for that row.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Usage:
    """
    One dated occurrence of a target word.

    gold_senses is present only for development scoring. definition and
    grouping are retained from the source row and are not clustering
    features. Subtask 1a induces senses from the sentence.
    """

    usage_id: str
    language: str
    target: str
    sentence: str
    year: int
    char_start: int | None = None
    char_end: int | None = None
    target_token_index: int | None = None
    gold_senses: tuple[str, ...] | None = None
    definition: str | None = None
    grouping: str | None = None

    def group_key(self) -> tuple[str, str]:
        """
        Identify the set of usages that share one sense inventory.

        Inputs:
            None. Language and target on this record are the input.

        Outputs:
            A pair of language code and case-folded target. English
            "mouse" and Swedish "mouse" stay in different inventories,
            while "Mouse" and "mouse" share one.
        """
        return (self.language, self.target.casefold())


@dataclass(frozen=True)
class Assignment:
    """
    Induced senses for one usage.

    senses holds one id for the default hard clustering. A second id is
    present only when the optional second-sense rule is enabled.
    """

    usage_id: str
    language: str
    target: str
    senses: tuple[str, ...]
