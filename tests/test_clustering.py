"""
Tests for cosine geometry and agglomerative sense induction.
"""

from __future__ import annotations

import numpy as np

from semeval_dwsi.clustering.assign import add_second_sense
from semeval_dwsi.clustering.word import induce_word
from semeval_dwsi.config import ClusteringSettings


def _settings(**overrides: object) -> ClusteringSettings:
    """
    Build clustering settings for a unit test.

    Inputs:
        overrides: Fields that differ from the hard-clustering default.

    Outputs:
        A ClusteringSettings object.
    """
    values: dict[str, object] = {
        "centering": True,
        "linkage": "average",
        "distance_threshold": 0.5,
        "max_clusters": 10,
        "min_cluster_size": 2,
        "second_sense_enabled": False,
        "second_sense_min_cosine": 0.55,
        "second_sense_max_margin": 0.05,
    }
    values.update(overrides)
    return ClusteringSettings(**values)  # type: ignore[arg-type]


def test_identical_usages_form_one_sense() -> None:
    """A word whose contexts are the same vector has one sense."""
    vectors = np.ones((6, 8))
    senses = induce_word(vectors, _settings())
    assert senses == [("1",)] * 6


def test_two_separated_groups_keep_two_senses() -> None:
    """Orthogonal groups inside the distance cut stay apart."""
    first = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (5, 1))
    second = np.tile(np.array([0.0, 1.0, 0.0, 0.0]), (5, 1))
    senses = induce_word(np.vstack([first, second]), _settings(centering=True))
    labels = [sense[0] for sense in senses]
    assert len(set(labels[:5])) == 1
    assert len(set(labels[5:])) == 1
    assert labels[0] != labels[5]


def test_distance_of_two_merges_orthogonal_senses() -> None:
    """A cut of 2 is the one-cluster control: cosine distance cannot exceed it."""
    senses = induce_word(np.eye(4), _settings(distance_threshold=2.0, min_cluster_size=1, centering=False))
    assert len({sense[0] for sense in senses}) == 1


def test_max_clusters_caps_a_fine_cut() -> None:
    """A fine cut is raised until at most the requested number of senses remain."""
    animal = np.tile(np.array([1.0, 0.0, 0.0]), (4, 1))
    near = np.tile(np.array([0.8, 0.6, 0.0]), (4, 1))
    far = np.tile(np.array([0.0, 0.0, 1.0]), (4, 1))
    senses = induce_word(
        np.vstack([animal, near, far]),
        _settings(
            distance_threshold=0.1,
            max_clusters=2,
            min_cluster_size=1,
            centering=False,
        ),
    )
    labels = [sense[0] for sense in senses]
    assert len(set(labels)) == 2
    assert len(set(labels[:8])) == 1
    assert labels[0] != labels[-1]


def test_singleton_is_attached_to_the_nearer_sense() -> None:
    """A one-usage cluster joins the centroid it is closer to."""
    animal = np.tile(np.array([1.0, 0.0, 0.0]), (5, 1))
    device = np.tile(np.array([0.0, 1.0, 0.0]), (5, 1))
    stray = np.array([[0.4, 1.0, 0.0]])
    senses = induce_word(
        np.vstack([animal, device, stray]),
        _settings(distance_threshold=0.02, min_cluster_size=2, centering=False),
    )
    labels = [sense[0] for sense in senses]
    assert len(set(labels[:5])) == 1
    assert len(set(labels[5:])) == 1
    assert labels[0] != labels[5]
    assert labels[5] == labels[-1]


def test_boundary_usage_can_receive_a_second_sense() -> None:
    """The optional rule adds an existing id and leaves the hard id first."""
    pure_animal = np.array([1.0, 0.0])
    pure_device = np.array([0.0, 1.0])
    bridge = np.array([0.75, 0.70])
    vectors = np.vstack([pure_animal, pure_animal, pure_device, pure_device, bridge])
    labels = np.array([1, 1, 2, 2, 1])
    assigned = add_second_sense(vectors, labels, min_cosine=0.5, max_margin=0.25)
    assert assigned[-1][0] == "1"
    assert "2" in assigned[-1]
    assert assigned[0] == ("1",)


def test_correlation_and_knn_modularity_separate_two_senses() -> None:
    """Graph clustering methods recover clean orthogonal sense groups."""
    first = np.tile(np.array([1.0, 0.0, 0.0]), (5, 1))
    second = np.tile(np.array([0.0, 1.0, 0.0]), (5, 1))
    vectors = np.vstack([first, second])

    for method in ("correlation", "knn_modularity"):
        senses = induce_word(
            vectors,
            _settings(
                cluster_method=method,
                centering=False,
                distance_threshold=0.5,
                knn_k=4,
            ),
        )
        labels = [sense[0] for sense in senses]
        assert len(set(labels[:5])) == 1
        assert len(set(labels[5:])) == 1
        assert labels[0] != labels[5]
