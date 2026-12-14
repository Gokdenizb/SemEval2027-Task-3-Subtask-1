"""
Cluster the prepared vectors of one target word.

pipeline.run calls induce_word once per word. This module orders the
geometry, the hierarchy cut, and the sense formatting. It does not read
files or score the result.
"""

from __future__ import annotations

import numpy as np

from semeval_dwsi.clustering.assign import to_sense_tuples
from semeval_dwsi.clustering.geometry import cosine_distance_matrix, prepare_vectors
from semeval_dwsi.clustering.induce import (
    build_linkage,
    correlation_clustering,
    knn_modularity_clustering,
    labels_from_linkage,
    merge_small_clusters,
)
from semeval_dwsi.config import ClusteringSettings


def induce_word(
    vectors: np.ndarray, settings: ClusteringSettings
) -> list[tuple[str, ...]]:
    """
    Induce senses for the usages of one target word.

    Inputs:
        vectors: Embedding rows in usage order, shape (n, d). The rows
            must already be restricted to a single language and target.
        settings: Distance cut, linkage, cluster cap, and the optional
            second-sense rule.

    Outputs:
        One sense tuple per input row, in the same order. A single usage
        receives the sense id "1".
    """
    matrix = np.asarray(vectors)
    if matrix.ndim != 2:
        raise ValueError("Usage vectors must be a matrix of shape (n, d).")
    count = matrix.shape[0]
    if count == 0:
        return []
    prepared = prepare_vectors(matrix, center=settings.centering)
    if count == 1:
        return [("1",)]
    distances = cosine_distance_matrix(prepared)
    if settings.cluster_method == "correlation":
        raw_labels = correlation_clustering(
            distances, settings.distance_threshold, settings.max_clusters
        )
    elif settings.cluster_method == "knn_modularity":
        raw_labels = knn_modularity_clustering(
            distances,
            settings.knn_k,
            settings.distance_threshold,
            settings.max_clusters,
        )
    else:
        linked = build_linkage(distances, settings.linkage)
        raw_labels = labels_from_linkage(
            linked, settings.distance_threshold, settings.max_clusters
        )
    labels = merge_small_clusters(prepared, raw_labels, settings.min_cluster_size)
    return to_sense_tuples(labels, prepared, settings)
