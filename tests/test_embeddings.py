"""
Tests for subword pooling and the embedding cache.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from semeval_dwsi.data.schema import Usage
from semeval_dwsi.embeddings.cache import CacheError, align_vectors, load_cache, save_cache
from semeval_dwsi.embeddings.layers import pool_target, vectors_from_batch


def test_mean_pooling_averages_only_the_target_subwords() -> None:
    """Tokens outside the target span do not enter the usage vector."""
    tokens = np.array([[1.0, 0.0], [3.0, 0.0], [10.0, 0.0]])
    pooled = pool_target(tokens, [0, 1], "mean")
    assert pooled.tolist() == pytest.approx([2.0, 0.0])
    assert pool_target(tokens, [2], "first").tolist() == pytest.approx([10.0, 0.0])


def test_several_layers_are_averaged_before_pooling() -> None:
    """mean_last_4 is the mean of the selected layer stack, then the target pool."""
    layer_batch = np.zeros((2, 1, 3, 2))
    layer_batch[0, 0] = 1.0
    layer_batch[1, 0] = 3.0
    pooled = vectors_from_batch(layer_batch, [3], [[0, 1]], "mean", ["u1"])
    assert pooled.shape == (1, 2)
    assert pooled[0].tolist() == pytest.approx([2.0, 2.0])


def test_cache_roundtrip_reorders_rows_and_rejects_a_different_layer(tmp_path: Path) -> None:
    """A cache is reusable only for the encoder signature that built it."""
    signature = {
        "model_name": "xlm-roberta-large",
        "model_revision": "",
        "layer": "last",
        "pooling": "mean",
        "max_length": "256",
    }
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    path = save_cache(tmp_path / "vectors", ["b", "a"], vectors, signature)
    loaded_ids, loaded_vectors = load_cache(path, signature)
    usages = [
        Usage("a", "en", "mouse", "The mouse ran.", 1900),
        Usage("b", "en", "mouse", "Click the mouse.", 1990),
    ]
    aligned = align_vectors(usages, loaded_ids, loaded_vectors)
    assert aligned.shape == (2, 2)
    assert aligned[0, 1] == pytest.approx(1.0)
    assert aligned[1, 0] == pytest.approx(1.0)
    other = dict(signature)
    other["layer"] = "mean_last_4"
    with pytest.raises(CacheError, match="different encoder"):
        load_cache(path, other)
