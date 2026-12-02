"""
Cut one target word's usages into hard sense clusters.

Average-linkage clustering reads a cosine distance matrix and does not
need the number of senses in advance. The distance threshold chooses the
cut. A cap on the number of clusters, and a merge of very small clusters,
keep a loose threshold from inventing a sense for a single odd sentence.
Ward linkage is not offered: it assumes Euclidean distance, and this
matrix is cosine distance.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from semeval_dwsi.clustering.geometry import cosine_similarity


def build_linkage(distance_matrix: np.ndarray, method: str) -> np.ndarray:
    """
    Build the hierarchy for one target word.

    Inputs:
        distance_matrix: Square symmetric cosine distances, shape (n, n),
            with n >= 2 and a zero diagonal.
        method: "average" or "complete".

    Outputs:
        A SciPy linkage matrix of shape (n - 1, 4). Each row records one
        merge and the cophenetic distance at which it happened.
    """
    if distance_matrix.ndim != 2 or distance_matrix.shape[0] != distance_matrix.shape[1]:
        raise ValueError("The linkage input must be a square distance matrix.")
    if distance_matrix.shape[0] < 2:
        raise ValueError("Linkage needs at least two usages.")
    if not np.isfinite(distance_matrix).all():
        raise ValueError("The distance matrix contains a non-finite value.")
    # squareform turns the square matrix into the condensed upper triangle
    # that linkage accepts. checks is false because the diagonal was already
    # forced to zero by the geometry step.
    condensed = squareform(distance_matrix, checks=False)
    # linkage merges the closest remaining clusters and returns the tree.
    return linkage(condensed, method=method)


def labels_from_linkage(
    linkage_matrix: np.ndarray, threshold: float, max_clusters: int
) -> np.ndarray:
    """
    Cut the hierarchy into sense ids.

    Inputs:
        linkage_matrix: Output of build_linkage.
        threshold: Maximum cophenetic cosine distance inside a cluster.
        max_clusters: Largest number of senses to return. When the
            threshold would create more, the cut is raised until the cap
            holds.

    Outputs:
        Integer labels of shape (n,). The integers are arbitrary until
        relabel_by_size runs.
    """
    # criterion "distance" groups observations whose cophenetic distance
    # is at most threshold. A smaller threshold yields more clusters.
    labels = fcluster(linkage_matrix, t=threshold, criterion="distance")
    if len(set(labels.tolist())) > max_clusters:
        # criterion "maxclust" raises the cut until at most max_clusters remain.
        labels = fcluster(linkage_matrix, t=max_clusters, criterion="maxclust")
    return np.asarray(labels, dtype=int)


def merge_small_clusters(
    vectors: np.ndarray, labels: np.ndarray, min_cluster_size: int
) -> np.ndarray:
    """
    Attach clusters smaller than the minimum size to the nearest large one.

    Inputs:
        vectors: Prepared usage matrix, shape (n, d), aligned with labels.
        labels: Hard cluster ids, one per row.
        min_cluster_size: Clusters smaller than this are dissolved. A value
            of 1 leaves every cluster in place.

    Outputs:
        Labels renumbered from 1 by descending cluster size. When every
        cluster is smaller than the minimum, the original cut is kept and
        only the renumbering is applied.
    """
    current = np.asarray(labels, dtype=int).copy()
    if min_cluster_size <= 1:
        return relabel_by_size(current)
    unique, counts = np.unique(current, return_counts=True)
    large = [
        int(label)
        for label, count in zip(unique, counts)
        if int(count) >= min_cluster_size
    ]
    if not large:
        return relabel_by_size(current)
    centroids = {
        label: np.mean(vectors[current == label], axis=0) for label in large
    }
    large_ids = set(large)
    for index, label in enumerate(current.tolist()):
        if int(label) in large_ids:
            continue
        current[index] = _nearest_label(vectors[index], centroids)
    return relabel_by_size(current)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """
    Renumber cluster ids from 1 in descending size order.

    Inputs:
        labels: Integer ids, one per usage.

    Outputs:
        Ids starting at 1. Ties keep the smaller original id first, so the
        numbering does not depend on row order beyond the cluster sizes.
    """
    counts: dict[int, int] = {}
    for label in np.asarray(labels, dtype=int).tolist():
        counts[int(label)] = counts.get(int(label), 0) + 1
    order = sorted(counts, key=lambda label: (-counts[label], label))
    mapping = {old: new for new, old in enumerate(order, start=1)}
    return np.asarray([mapping[int(label)] for label in labels.tolist()], dtype=int)


def _nearest_label(vector: np.ndarray, centroids: dict[int, np.ndarray]) -> int:
    """
    Choose the centroid closest in cosine distance.

    Inputs:
        vector: One usage vector.
        centroids: Cluster id to the mean vector of that cluster.

    Outputs:
        The id of the nearest centroid. An exact tie selects the smaller id.
    """
    # min walks the ids in numeric order, so a distance tie is stable.
    return min(
        sorted(centroids),
        key=lambda label: 1.0 - cosine_similarity(vector, centroids[label]),
    )
