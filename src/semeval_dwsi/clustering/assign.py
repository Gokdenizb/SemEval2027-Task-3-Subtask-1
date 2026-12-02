"""
Turn hard cluster ids into the sense tuples written for Subtask 1a.

The default result is one sense per usage. The optional second sense
records a second existing cluster when a usage sits near the boundary
between two centroids. It does not create a new sense id.
"""

from __future__ import annotations

import numpy as np

from semeval_dwsi.clustering.geometry import cosine_similarity
from semeval_dwsi.config import ClusteringSettings


def to_sense_tuples(
    labels: np.ndarray, vectors: np.ndarray, settings: ClusteringSettings
) -> list[tuple[str, ...]]:
    """
    Format cluster ids as sense tuples.

    Inputs:
        labels: Hard ids after small-cluster merging, one per usage.
        vectors: Prepared vectors aligned with labels.
        settings: Clustering decisions. second_sense_enabled selects the
            optional boundary rule.

    Outputs:
        One tuple per usage. Each tuple contains the primary id and, when
        the boundary rule fires, one additional existing id. The primary
        id is first.
    """
    if not settings.second_sense_enabled:
        return [(str(int(label)),) for label in np.asarray(labels).tolist()]
    return add_second_sense(
        vectors,
        labels,
        min_cosine=settings.second_sense_min_cosine,
        max_margin=settings.second_sense_max_margin,
    )


def add_second_sense(
    vectors: np.ndarray,
    labels: np.ndarray,
    min_cosine: float,
    max_margin: float,
) -> list[tuple[str, ...]]:
    """
    Add a second sense id when a usage is close to two centroids.

    Inputs:
        vectors: Prepared usage matrix aligned with labels.
        labels: Hard cluster ids.
        min_cosine: The second centroid must reach at least this cosine
            with the usage.
        max_margin: The gap between the primary cosine and the second
            cosine must be at most this value. A small gap means the
            usage is near the boundary.

    Outputs:
        Sense tuples. Usages in a one-sense word stay single-label.
        The primary hard id remains first.
    """
    label_array = np.asarray(labels, dtype=int)
    unique = sorted(int(label) for label in set(label_array.tolist()))
    if len(unique) < 2:
        return [(str(int(label)),) for label in label_array.tolist()]
    centroids = {
        label: np.mean(vectors[label_array == label], axis=0) for label in unique
    }
    assigned: list[tuple[str, ...]] = []
    for vector, label in zip(vectors, label_array.tolist()):
        primary = int(label)
        primary_cosine = cosine_similarity(vector, centroids[primary])
        others = [candidate for candidate in unique if candidate != primary]
        second = max(
            others,
            key=lambda candidate: cosine_similarity(vector, centroids[candidate]),
        )
        second_cosine = cosine_similarity(vector, centroids[second])
        gap = primary_cosine - second_cosine
        if second_cosine >= min_cosine and gap <= max_margin:
            assigned.append((str(primary), str(second)))
        else:
            assigned.append((str(primary),))
    return assigned
