"""
Tests for Subtask 1b (Sense Dynamics): period binning, smoothed sense
distributions, consecutive-period JSD, Spearman evaluation, and the
standalone predict_dynamics.py script.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from semeval_dwsi.config import (
    ConfigError,
    DynamicsSettings,
    load_config,
    project_config_from_mapping,
)
from semeval_dwsi.data.schema import Assignment, Usage
from semeval_dwsi.dynamics.change import (
    compute_gold_changes,
    compute_word_changes,
    jensen_shannon_divergence,
    rank_changes_by_language,
)
from semeval_dwsi.dynamics.distributions import build_all_distributions
from semeval_dwsi.dynamics.periods import assign_periods
from semeval_dwsi.embeddings.cache import save_cache
from semeval_dwsi.metrics.dynamics import (
    dynamics_selection_score,
    load_gold_change_scores,
    score_dynamics,
    score_dynamics_official,
    spearman_correlation,
)
from semeval_dwsi.submission.write import (
    read_dynamics_submission,
    write_dynamics_submission,
    write_official_subtask1_zip,
    write_submission,
)

ROOT = Path(__file__).resolve().parents[1]


def _usage(
    usage_id: str,
    language: str,
    target: str,
    year: int,
    *,
    gold: tuple[str, ...] | None = None,
    grouping: str | None = None,
) -> Usage:
    return Usage(
        usage_id=usage_id,
        language=language,
        target=target,
        sentence=f"Example sentence with {target}.",
        year=year,
        gold_senses=gold,
        grouping=grouping,
    )


def test_subtask1b_config_loads_with_small_smoothing() -> None:
    """configs/subtask1b.yaml enables small additive smoothing by default."""
    config = load_config(ROOT / "configs" / "subtask1b.yaml")
    assert config.dynamics.n_periods == 10
    assert config.dynamics.smoothing_alpha == pytest.approx(0.5)
    assert config.dynamics.aggregation == "mean"
    assert config.dynamics.empty_period_policy == "skip"
    assert config.dynamics.multi_sense_weighting == "fractional"


def test_invalid_dynamics_config_is_rejected() -> None:
    """Unknown keys or non-increasing period boundaries raise ConfigError."""
    with pytest.raises(ConfigError, match="Unknown dynamics keys"):
        project_config_from_mapping({"dynamics": {"unknown_key": 1}})
    with pytest.raises(ConfigError, match="strictly increasing"):
        project_config_from_mapping({"dynamics": {"period_boundaries": [1950, 1950]}})


def test_explicit_grouping_sorts_numerically_not_lexicographically() -> None:
    """Explicit period labels like P2 and P10 are ordered chronologically."""
    usages = [
        _usage("u1", "en", "mouse", 1995, grouping="P10"),
        _usage("u2", "en", "mouse", 1905, grouping="P2"),
        _usage("u3", "en", "mouse", 1885, grouping="P1"),
    ]
    periods = assign_periods(usages, DynamicsSettings(period_mode="auto"))
    assert periods["en"].labels == ("P1", "P2", "P10")
    assert periods["en"].index_by_usage_id == {"u3": 0, "u2": 1, "u1": 2}


def test_year_binning_and_explicit_boundaries() -> None:
    """Years bin into equal-width periods or explicit boundary intervals."""
    usages = [
        _usage("u1", "en", "mouse", 1900),
        _usage("u2", "en", "mouse", 1950),
        _usage("u3", "en", "mouse", 1999),
    ]
    binned = assign_periods(usages, DynamicsSettings(n_periods=2, period_mode="year_bins"))
    assert len(binned["en"].labels) == 2
    assert binned["en"].index_by_usage_id["u1"] == 0
    assert binned["en"].index_by_usage_id["u3"] == 1

    bounded = assign_periods(
        usages, DynamicsSettings(period_boundaries=(1925, 1975))
    )
    assert bounded["en"].labels == ("<1925", "1925-1974", ">=1975")
    assert bounded["en"].index_by_usage_id == {"u1": 0, "u2": 1, "u3": 2}


def test_jsd_properties_and_smoothing() -> None:
    """Identical distributions have JSD 0; disjoint distributions have JSD 1."""
    p = np.array([1.0, 0.0])
    q = np.array([0.0, 1.0])
    assert jensen_shannon_divergence(p, p, base=2.0, squared=True) == pytest.approx(0.0)
    assert jensen_shannon_divergence(p, q, base=2.0, squared=True) == pytest.approx(1.0)
    assert jensen_shannon_divergence(p, q, base=2.0, squared=False) == pytest.approx(1.0)

    # Fractional weighting on multi-sense usages preserves total mass per usage.
    usages = [
        _usage("u1", "en", "mouse", 1900, grouping="1"),
        _usage("u2", "en", "mouse", 1950, grouping="2"),
    ]
    senses_by_id = {"u1": ("1", "2"), "u2": ("1",)}
    dists = build_all_distributions(
        usages,
        senses_by_id,
        DynamicsSettings(smoothing_alpha=0.5, multi_sense_weighting="fractional"),
    )
    assert dists[0].period_totals.tolist() == pytest.approx([1.0, 1.0])
    assert dists[0].distributions[0].tolist() == pytest.approx([0.5, 0.5])
    assert dists[0].distributions[1].tolist() == pytest.approx([0.75, 0.25])


def test_change_ranking_and_spearman_invariance() -> None:
    """
    A word whose sense completely shifts ranks above a stable word, and
    Spearman rho is invariant to arbitrary sense id renaming.
    """
    usages = [
        # "mouse" shifts completely from sense A in period 1 to sense B in period 2.
        _usage("m1", "en", "mouse", 1900, gold=("animal",), grouping="1"),
        _usage("m2", "en", "mouse", 1905, gold=("animal",), grouping="1"),
        _usage("m3", "en", "mouse", 1995, gold=("device",), grouping="2"),
        _usage("m4", "en", "mouse", 2000, gold=("device",), grouping="2"),
        # "bank" shifts partially.
        _usage("b1", "en", "bank", 1900, gold=("river",), grouping="1"),
        _usage("b2", "en", "bank", 1905, gold=("river",), grouping="1"),
        _usage("b3", "en", "bank", 1995, gold=("river",), grouping="2"),
        _usage("b4", "en", "bank", 2000, gold=("finance",), grouping="2"),
        # "apple" stays completely stable.
        _usage("a1", "en", "apple", 1900, gold=("fruit",), grouping="1"),
        _usage("a2", "en", "apple", 1905, gold=("fruit",), grouping="1"),
        _usage("a3", "en", "apple", 1995, gold=("fruit",), grouping="2"),
        _usage("a4", "en", "apple", 2000, gold=("fruit",), grouping="2"),
    ]
    # Predicted uses arbitrary numeric sense ids with the same grouping.
    assignments = [
        Assignment("m1", "en", "mouse", ("1",)),
        Assignment("m2", "en", "mouse", ("1",)),
        Assignment("m3", "en", "mouse", ("2",)),
        Assignment("m4", "en", "mouse", ("2",)),
        Assignment("b1", "en", "bank", ("1",)),
        Assignment("b2", "en", "bank", ("1",)),
        Assignment("b3", "en", "bank", ("1",)),
        Assignment("b4", "en", "bank", ("2",)),
        Assignment("a1", "en", "apple", ("1",)),
        Assignment("a2", "en", "apple", ("1",)),
        Assignment("a3", "en", "apple", ("1",)),
        Assignment("a4", "en", "apple", ("1",)),
    ]
    settings = DynamicsSettings(smoothing_alpha=0.5, period_mode="grouping")
    gold_changes = compute_gold_changes(usages, settings)
    pred_changes = compute_word_changes(usages, assignments, settings)

    ranked = rank_changes_by_language(pred_changes)["en"]
    assert [entry.target for entry in ranked] == ["mouse", "bank", "apple"]
    assert ranked[0].change_score > ranked[1].change_score > ranked[2].change_score
    assert ranked[2].change_score == pytest.approx(0.0)

    report = score_dynamics(gold_changes, pred_changes)
    assert report.per_language["en"] == pytest.approx(1.0)
    assert dynamics_selection_score(report) == pytest.approx(1.0)

    rho_rev, _p = spearman_correlation([0.8, 0.4, 0.0], [0.0, 0.4, 0.8])
    assert rho_rev == pytest.approx(-1.0)


def test_dynamics_submission_roundtrip_and_gold_loader(tmp_path: Path) -> None:
    """Writing and reading Track 1b TSV preserves language ranking and scores."""
    usages = [
        _usage("m1", "en", "mouse", 1900, grouping="1"),
        _usage("m2", "en", "mouse", 2000, grouping="2"),
        _usage("a1", "en", "apple", 1900, grouping="1"),
        _usage("a2", "en", "apple", 2000, grouping="2"),
    ]
    assignments = [
        Assignment("m1", "en", "mouse", ("1",)),
        Assignment("m2", "en", "mouse", ("2",)),
        Assignment("a1", "en", "apple", ("1",)),
        Assignment("a2", "en", "apple", ("1",)),
    ]
    changes = compute_word_changes(usages, assignments, DynamicsSettings(smoothing_alpha=0.5))
    path = tmp_path / "dynamics.tsv"
    write_dynamics_submission(path, changes, header=True, include_period_jsds=True)

    rows = read_dynamics_submission(path, header=True)
    assert [target for _lang, target, _score in rows] == ["mouse", "apple"]
    loaded_gold = load_gold_change_scores(path)
    assert score_dynamics(loaded_gold, changes).per_language["en"] == pytest.approx(1.0)


def test_predict_dynamics_cli_from_assignments_and_cache(tmp_path: Path) -> None:
    """Standalone predict_dynamics.py runs both from --assignments and from --cache."""
    usages_path = tmp_path / "usages.jsonl"
    usages_path.write_text(
        "\n".join(
            [
                '{"usage_id": "m1", "language": "en", "target": "mouse", "sentence": "The mouse ran.", "year": 1891, "char_start": 4, "char_end": 9, "period": "1"}',
                '{"usage_id": "m2", "language": "en", "target": "mouse", "sentence": "A mouse ran.", "year": 1895, "char_start": 2, "char_end": 7, "period": "1"}',
                '{"usage_id": "m3", "language": "en", "target": "mouse", "sentence": "Click mouse now.", "year": 1998, "char_start": 6, "char_end": 11, "period": "2"}',
                '{"usage_id": "m4", "language": "en", "target": "mouse", "sentence": "Use mouse here.", "year": 2002, "char_start": 4, "char_end": 9, "period": "2"}',
                '{"usage_id": "a1", "language": "en", "target": "apple", "sentence": "Eat apple now.", "year": 1892, "char_start": 4, "char_end": 9, "period": "1"}',
                '{"usage_id": "a2", "language": "en", "target": "apple", "sentence": "Red apple pie.", "year": 1896, "char_start": 4, "char_end": 9, "period": "1"}',
                '{"usage_id": "a3", "language": "en", "target": "apple", "sentence": "Sweet apple juice.", "year": 1999, "char_start": 6, "char_end": 11, "period": "2"}',
                '{"usage_id": "a4", "language": "en", "target": "apple", "sentence": "Green apple tree.", "year": 2003, "char_start": 6, "char_end": 11, "period": "2"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1) Run from an existing Track 1a assignments file.
    assignments_path = tmp_path / "subtask1a.tsv"
    write_submission(
        assignments_path,
        [
            Assignment("m1", "en", "mouse", ("1",)),
            Assignment("m2", "en", "mouse", ("1",)),
            Assignment("m3", "en", "mouse", ("2",)),
            Assignment("m4", "en", "mouse", ("2",)),
            Assignment("a1", "en", "apple", ("1",)),
            Assignment("a2", "en", "apple", ("1",)),
            Assignment("a3", "en", "apple", ("1",)),
            Assignment("a4", "en", "apple", ("1",)),
        ],
        header=True,
    )
    out_from_assign = tmp_path / "dynamics_from_assign.tsv"
    res_assign = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "predict_dynamics.py"),
            "--usages",
            str(usages_path),
            "--config",
            str(ROOT / "configs" / "subtask1b.yaml"),
            "--assignments",
            str(assignments_path),
            "--output",
            str(out_from_assign),
            "--include-period-jsds",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res_assign.returncode == 0, res_assign.stderr
    rows_assign = read_dynamics_submission(out_from_assign, header=True)
    assert [target for _lang, target, _score in rows_assign] == ["mouse", "apple"]
    assert rows_assign[0][2] > rows_assign[1][2]

    # 2) Run directly from a vector cache (no torch needed).
    signature = {
        "model_name": "xlm-roberta-large",
        "model_revision": "",
        "layer": "last",
        "pooling": "mean",
        "max_length": "256",
    }
    vectors = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    cache_path = save_cache(
        tmp_path / "cache.npz",
        ["m1", "m2", "m3", "m4", "a1", "a2", "a3", "a4"],
        vectors,
        signature,
    )
    out_from_cache = tmp_path / "dynamics_from_cache.tsv"
    res_cache = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "predict_dynamics.py"),
            "--usages",
            str(usages_path),
            "--config",
            str(ROOT / "configs" / "subtask1b.yaml"),
            "--cache",
            str(cache_path),
            "--output",
            str(out_from_cache),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res_cache.returncode == 0, res_cache.stderr
    rows_cache = read_dynamics_submission(out_from_cache, header=True)
    assert [target for _lang, target, _score in rows_cache] == ["mouse", "apple"]
    assert rows_cache[0][2] == pytest.approx(rows_assign[0][2])


def test_official_zip_format_and_pairwise_spearman(tmp_path: Path) -> None:
    """Official ZIP writes <LANG>_subtask1.jsonl at root with integer labels."""
    import json
    import zipfile

    usages = [
        _usage(f"m_p1_{i}", "sv", "mus", 1881, gold=("1",), grouping="1880-1883")
        for i in range(10)
    ] + [
        _usage(f"m_p2_{i}", "sv", "mus", 1890, gold=("2",), grouping="1888-1891")
        for i in range(10)
    ] + [
        _usage(f"a_p1_{i}", "sv", "apa", 1881, gold=("1",), grouping="1880-1883")
        for i in range(10)
    ] + [
        _usage(f"a_p2_{i}", "sv", "apa", 1890, gold=("1",), grouping="1888-1891")
        for i in range(10)
    ]
    assignments = [
        Assignment(u.usage_id, u.language, u.target, u.gold_senses or ("1",))
        for u in usages
    ]

    report = score_dynamics_official(usages, assignments, min_instances=10)
    assert report.per_language["sv"] == pytest.approx(1.0)
    assert report.languages[0].n_words == 2

    zip_path = tmp_path / "submission.zip"
    members = write_official_subtask1_zip(zip_path, assignments)
    assert members == ["SV_subtask1.jsonl"]
    with zipfile.ZipFile(zip_path) as archive:
        lines = archive.read("SV_subtask1.jsonl").decode("utf-8").strip().splitlines()
    assert len(lines) == len(assignments)
    first = json.loads(lines[0])
    assert set(first.keys()) == {"word", "sentence_id", "label"}
    assert first["label"] == [1]
