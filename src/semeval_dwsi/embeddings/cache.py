"""
Store and reload target-word vectors.

Encoding xlm-roberta-large is the expensive step. Clustering experiments
read this cache instead of running the model again. The cache carries the
encoder signature, and a mismatch is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from semeval_dwsi.data.schema import Usage


class CacheError(ValueError):
    """A vector cache is missing, mismatched, or incomplete."""


def save_cache(
    path: Path | str,
    usage_ids: list[str] | tuple[str, ...],
    vectors: np.ndarray,
    signature: dict[str, str],
) -> Path:
    """
    Write usage vectors and the encoder signature.

    Inputs:
        path: Destination. A suffix other than .npz is replaced with .npz.
        usage_ids: Row ids parallel to vectors.
        vectors: Matrix of shape (n, d).
        signature: EncoderSettings.signature output.

    Outputs:
        The path that was written.
    """
    output = Path(path)
    if output.suffix != ".npz":
        output = output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(usage_ids):
        raise CacheError("Cache ids and vectors must describe the same number of usages.")
    if not np.isfinite(matrix).all():
        raise CacheError("Refusing to store a non-finite embedding.")
    # savez_compressed stores the ids, the float32 matrix, and the encoder
    # signature as JSON. allow_pickle stays unused on read.
    np.savez_compressed(
        output,
        ids=np.asarray(list(usage_ids)),
        vectors=matrix,
        meta_json=np.asarray(json.dumps(signature)),
    )
    return output


def load_cache(
    path: Path | str, expected_signature: dict[str, str]
) -> tuple[list[str], np.ndarray]:
    """
    Read a vector cache that was built by this encoder setup.

    Inputs:
        path: .npz file written by save_cache.
        expected_signature: Signature of the encoder the caller wants.

    Outputs:
        Usage ids and a float32 matrix of shape (n, d), in cache order.
        The caller reorders the rows to match a usage file.

    Raises:
        CacheError: The file is absent or was built with another layer,
            pooling, length, or model.
    """
    source = Path(path)
    if not source.is_file():
        raise CacheError(f"Vector cache does not exist: {source}")
    # np.load reads the three arrays. allow_pickle is false, so the file
    # cannot carry executable objects.
    with np.load(source, allow_pickle=False) as blob:
        usage_ids = [str(item) for item in blob["ids"].tolist()]
        vectors = np.asarray(blob["vectors"])
        signature = json.loads(blob["meta_json"].item())
    if not _signatures_match(signature, expected_signature):
        raise CacheError(
            "The cache was built with a different encoder. "
            f"Cache: {signature}. Requested: {expected_signature}."
        )
    if len(usage_ids) != vectors.shape[0]:
        raise CacheError("The cache ids and vectors have different lengths.")
    return usage_ids, vectors


def align_vectors(
    usages: list[Usage] | tuple[Usage, ...],
    usage_ids: list[str],
    vectors: np.ndarray,
) -> np.ndarray:
    """
    Reorder cached rows to follow a usage list.

    Inputs:
        usages: Records in the order clustering should see.
        usage_ids: Ids stored in the cache, parallel to vectors.
        vectors: Cached matrix.

    Outputs:
        A float64 matrix with one row per usage, in usage order. Extra
        cached rows are ignored, so a cache of a larger file can serve
        a development subset.

    Raises:
        CacheError: An id is duplicated in the cache or missing for a usage.
    """
    if len(usage_ids) != len(vectors):
        raise CacheError("The cache ids and vectors have different lengths.")
    index: dict[str, int] = {}
    for row, usage_id in enumerate(usage_ids):
        if usage_id in index:
            raise CacheError(f"Duplicate cached usage id {usage_id}.")
        index[usage_id] = row
    missing = [usage.usage_id for usage in usages if usage.usage_id not in index]
    if missing:
        preview = ", ".join(missing[:5])
        raise CacheError(
            f"The cache is missing {len(missing)} usages, including {preview}."
        )
    rows = [index[usage.usage_id] for usage in usages]
    # Integer fancy indexing copies the cache rows into usage order.
    return np.asarray(vectors, dtype=np.float64)[np.asarray(rows, dtype=int)]


def _signatures_match(stored: object, expected: dict[str, str]) -> bool:
    """
    Compare two encoder signatures.

    Inputs:
        stored: Object read from the cache JSON.
        expected: Signature requested by the current config.

    Outputs:
        True when model, revision, layer, pooling, and max length agree
        as strings.
    """
    if not isinstance(stored, dict):
        return False
    keys = ("model_name", "model_revision", "layer", "pooling", "max_length")
    return all(str(stored.get(key)) == str(expected.get(key)) for key in keys)
