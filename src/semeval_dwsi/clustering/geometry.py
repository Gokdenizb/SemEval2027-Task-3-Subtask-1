"""
Prepare embedding matrices for cosine clustering.

Centering is done per target word. It removes the direction shared by
every usage of that word so the remaining distance reflects the local
context. The publication year is not a column of this matrix.
"""

from __future__ import annotations

import numpy as np


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """
    Scale each row to unit length.

    Inputs:
        matrix: Array of shape (n, d).

    Outputs:
        A float64 array of the same shape. A row whose length is near
        zero stays a zero row instead of being scaled into noise.
    """
    values = np.asarray(matrix, dtype=np.float64)
    # linalg.norm returns the Euclidean length of each usage vector.
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    safe = np.where(norms >= 1e-12, norms, 1.0)
    scaled = values / safe
    scaled[norms[:, 0] < 1e-12] = 0.0
    return scaled


def prepare_vectors(vectors: np.ndarray, center: bool) -> np.ndarray:
    """
    Normalize usage vectors and optionally remove their common direction.

    Inputs:
        vectors: Embedding matrix of shape (n, d) for one target word.
        center: When true, subtract the mean row before normalizing again.

    Outputs:
        A float64 matrix of shape (n, d). Rows are unit length except a
        row that was exactly zero in the input.

    Raises:
        ValueError: The matrix is empty or contains a non-finite value.
    """
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Expected a non-empty embedding matrix of shape (n, d).")
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains a non-finite value.")
    normalized = l2_normalize(matrix)
    if not center or matrix.shape[0] == 1:
        return normalized
    # The mean is the direction shared by the lemma. Subtracting it leaves
    # the variation that clustering can treat as sense.
    residuals = normalized - normalized.mean(axis=0, keepdims=True)
    recentered = l2_normalize(residuals)
    collapsed = np.linalg.norm(residuals, axis=1) < 1e-8
    if np.any(collapsed):
        # A usage that sits on the mean has no residual direction. Put its
        # original normalized vector back so it still has a position.
        recentered[collapsed] = normalized[collapsed]
    return recentered


def cosine_distance_matrix(vectors: np.ndarray) -> np.ndarray:
    """
    Build pairwise cosine distances for unit-length rows.

    Inputs:
        vectors: Matrix of shape (n, d), n >= 2, produced by prepare_vectors.

    Outputs:
        A symmetric matrix of shape (n, n). A distance of 0 means the same
        direction. A distance of 2 means opposite directions. The diagonal
        is 0.
    """
    if vectors.ndim != 2 or vectors.shape[0] < 2:
        raise ValueError("Cosine distances need at least two usage vectors.")
    # matmul of unit rows is their cosine similarity.
    similarity = np.matmul(vectors, vectors.T)
    distance = 1.0 - similarity
    # Clip removes 1e-16 overflow around identical and opposite vectors.
    np.clip(distance, 0.0, 2.0, out=distance)
    distance = (distance + distance.T) * 0.5
    np.fill_diagonal(distance, 0.0)
    if not np.isfinite(distance).all():
        raise ValueError("The cosine distance matrix contains a non-finite value.")
    return distance


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """
    Cosine similarity of two vectors.

    Inputs:
        left: First vector.
        right: Second vector.

    Outputs:
        Similarity in [-1, 1]. A zero-length vector has similarity 0.
    """
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < 1e-12 or right_norm < 1e-12:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))
