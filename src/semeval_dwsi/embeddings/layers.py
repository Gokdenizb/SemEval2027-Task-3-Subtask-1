"""
Pool target subwords out of a contextual hidden-state tensor.

The encoder owns the transformer call. This module is the part that can
be checked without the weights: given token vectors and the positions of
the target, it returns one vector per usage.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pool_target(
    token_vectors: np.ndarray, indices: Sequence[int], pooling: str
) -> np.ndarray:
    """
    Reduce the target's subword vectors to one vector.

    Inputs:
        token_vectors: Hidden states for one sentence, shape (seq, d).
        indices: Positions of the subwords that cover the target.
        pooling: "mean" averages those rows. "first" keeps the first one.

    Outputs:
        A vector of shape (d,).
    """
    if pooling not in {"mean", "first"}:
        raise ValueError("pooling must be 'mean' or 'first'.")
    if len(indices) == 0:
        raise ValueError("The target has no subword positions to pool.")
    # Integer indexing gathers the subword rows that cover the target.
    selected = token_vectors[np.asarray(list(indices), dtype=int)]
    if pooling == "first":
        return np.asarray(selected[0], dtype=np.float64)
    # mean reduces the subword axis and leaves the hidden dimension.
    return np.asarray(selected.mean(axis=0), dtype=np.float64)


def vectors_from_batch(
    layer_batch: np.ndarray,
    lengths: Sequence[int],
    target_positions: Sequence[Sequence[int]],
    pooling: str,
    usage_ids: Sequence[str],
) -> np.ndarray:
    """
    Pool every usage in one padded encoder batch.

    Inputs:
        layer_batch: Hidden states shaped (layers, batch, seq, dim), or
            (batch, seq, dim) when a single layer is already selected.
            Several layers are averaged before pooling.
        lengths: Unpadded token count of each row.
        target_positions: Target subword positions inside each row.
        pooling: "mean" or "first", forwarded to pool_target.
        usage_ids: Row ids, used when a target position is missing.

    Outputs:
        A matrix of shape (batch, dim), one pooled target vector per usage.
    """
    stacked = _as_layer_stack(layer_batch)
    if stacked.shape[1] != len(lengths):
        raise ValueError("The batch size and the length list disagree.")
    # Mean over the layer axis. One layer is unchanged by the mean.
    merged = stacked.mean(axis=0)
    rows = []
    for index, length in enumerate(lengths):
        positions = list(target_positions[index])
        if any(position < 0 or position >= length for position in positions):
            raise ValueError(
                f"{usage_ids[index]}: a target subword lies outside the token window."
            )
        try:
            pooled = pool_target(merged[index, :length], positions, pooling)
        except ValueError as exc:
            raise ValueError(f"{usage_ids[index]}: {exc}") from exc
        rows.append(pooled)
    return np.stack(rows, axis=0)


def _as_layer_stack(layer_batch: np.ndarray) -> np.ndarray:
    """
    Present hidden states as (layers, batch, seq, dim).

    Inputs:
        layer_batch: A 3-dimensional batch or a 4-dimensional layer stack.

    Outputs:
        A 4-dimensional array. A single layer gains a leading axis of size 1.
    """
    array = np.asarray(layer_batch, dtype=np.float64)
    if array.ndim == 3:
        return array[None, ...]
    if array.ndim == 4:
        return array
    raise ValueError("Hidden states must have shape (batch, seq, dim) or (layers, batch, seq, dim).")
