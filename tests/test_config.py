"""
Tests for the experiment file and the xlm-roberta-large default.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from semeval_dwsi.config import ConfigError, load_config, project_config_from_mapping

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_selects_xlm_roberta_large() -> None:
    """The shipped config names the frozen encoder used by Subtask 1a."""
    config = load_config(ROOT / "configs" / "subtask1a.yaml")
    assert config.encoder.model_name == "xlm-roberta-large"
    assert config.encoder.layer == "last"
    assert config.encoder.pooling == "mean"
    assert config.clustering.centering is True
    assert config.clustering.second_sense_enabled is False


def test_unknown_config_key_is_rejected() -> None:
    """A typo in the experiment file is an error rather than a silent default."""
    with pytest.raises(ConfigError, match="Unknown config keys"):
        project_config_from_mapping({"model_name": "xlm-roberta-large", "extra": 1})


def test_second_sense_flag_must_be_boolean() -> None:
    """The string 'false' must not be read as enabled."""
    with pytest.raises(ConfigError, match="enabled"):
        project_config_from_mapping({"second_sense": {"enabled": "false"}})
