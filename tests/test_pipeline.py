"""
Tests for per-word induction, scoring, and the submission file.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from semeval_dwsi.config import ClusteringSettings
from semeval_dwsi.data.schema import Usage
from semeval_dwsi.embeddings.cache import save_cache
from semeval_dwsi.pipeline.run import induce_assignments, score_assignments
from semeval_dwsi.submission.write import read_submission, write_submission

ROOT = Path(__file__).resolve().parents[1]


def _settings() -> ClusteringSettings:
    """
    Clustering settings that separate orthogonal test vectors.

    Inputs:
        None.

    Outputs:
        Hard clustering with centering and a cosine cut of 0.5.
    """
    return ClusteringSettings(
        centering=True,
        linkage="average",
        distance_threshold=0.5,
        max_clusters=10,
        min_cluster_size=1,
        second_sense_enabled=False,
        second_sense_min_cosine=0.55,
        second_sense_max_margin=0.05,
    )


def _usage(usage_id: str, language: str, target: str, gold: str, year: int) -> Usage:
    """
    Build a labeled usage whose sentence is not read by the clusterer.

    Inputs:
        usage_id: Unique id.
        language: Language code.
        target: Lemma.
        gold: Single gold sense name.
        year: Publication year. Induction does not read it.

    Outputs:
        A Usage with that gold label.
    """
    return Usage(
        usage_id=usage_id,
        language=language,
        target=target,
        sentence=f"This mentions {target}.",
        year=year,
        gold_senses=(gold,),
    )


def test_each_language_is_clustered_on_its_own_and_gold_names_need_not_match() -> None:
    """English and Swedish inventories are separate, and BCubed ignores id strings."""
    usages = [
        _usage("a", "en", "mouse", "animal", 1890),
        _usage("b", "en", "mouse", "animal", 1990),
        _usage("c", "en", "mouse", "device", 1890),
        _usage("d", "en", "mouse", "device", 2000),
        _usage("e", "sv", "mus", "animal", 1890),
        _usage("f", "sv", "mus", "device", 2000),
    ]
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    assignments = induce_assignments(usages, vectors, _settings())
    english = [item.senses for item in assignments if item.language == "en"]
    assert english[0] == english[1]
    assert english[0] != english[2]
    report = score_assignments(usages, assignments)
    assert report.per_language["en"] == pytest.approx(1.0)
    assert report.per_language["sv"] == pytest.approx(1.0)


def test_submission_roundtrip_preserves_order_and_multiple_senses(tmp_path: Path) -> None:
    """The TSV keeps file order and writes both senses of a boundary usage."""
    from semeval_dwsi.data.schema import Assignment

    assignments = [
        Assignment("u2", "en", "mouse", ("1", "2")),
        Assignment("u1", "en", "mouse", ("1",)),
    ]
    path = tmp_path / "submission.tsv"
    write_submission(path, assignments, header=True)
    assert read_submission(path, header=True) == [("u2", ("1", "2")), ("u1", ("1",))]


def test_predict_script_clusters_a_cache_without_the_model(tmp_path: Path) -> None:
    """Prediction from a cache writes a sense for every usage."""
    usages_path = tmp_path / "usages.jsonl"
    usages_path.write_text(
        "\n".join(
            [
                '{"usage_id": "a", "language": "en", "target": "mouse", "sentence": "The mouse ran.", "year": 1891, "char_start": 4, "char_end": 9, "gold_senses": ["animal"]}',
                '{"usage_id": "b", "language": "en", "target": "mouse", "sentence": "A mouse ran.", "year": 1901, "char_start": 2, "char_end": 7, "gold_senses": ["animal"]}',
                '{"usage_id": "c", "language": "en", "target": "mouse", "sentence": "Click mouse now.", "year": 1999, "char_start": 6, "char_end": 11, "gold_senses": ["device"]}',
                '{"usage_id": "d", "language": "en", "target": "mouse", "sentence": "Use mouse here.", "year": 2001, "char_start": 4, "char_end": 9, "gold_senses": ["device"]}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    signature = {
        "model_name": "xlm-roberta-large",
        "model_revision": "",
        "layer": "last",
        "pooling": "mean",
        "max_length": "256",
    }
    vectors = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
        dtype=np.float32,
    )
    cache = save_cache(tmp_path / "cache.npz", ["a", "b", "c", "d"], vectors, signature)
    output = tmp_path / "submission.tsv"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "predict.py"),
            "--usages",
            str(usages_path),
            "--config",
            str(ROOT / "configs" / "subtask1a.yaml"),
            "--cache",
            str(cache),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    rows = read_submission(output, header=True)
    assert [usage_id for usage_id, _senses in rows] == ["a", "b", "c", "d"]
    assert rows[0][1] == rows[1][1]
    assert rows[0][1] != rows[2][1]
    assert rows[2][1] == rows[3][1]
