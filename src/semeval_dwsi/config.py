"""
Load and validate the Subtask 1 experiment configuration.

The encoder, the clustering cut, the Track 1b dynamics settings, and the
submission layout are decided here. Every other module receives a
ProjectConfig and does not read YAML.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """The experiment file is missing a decision or names an unknown one."""


@dataclass(frozen=True)
class EncoderSettings:
    """
    How one usage becomes a vector.

    The published model name for this project is xlm-roberta-large.
    The publication year and any sense definition are not encoder inputs.
    """

    model_name: str
    model_revision: str | None
    layer: str | int
    pooling: str
    max_length: int
    batch_size: int
    device: str

    def signature(self) -> dict[str, str]:
        """
        Identify the vectors this encoder produces.

        Inputs:
            None. The fields of this object are the input.

        Outputs:
            A string map stored in a vector cache. A later run may reuse
            the cache only when its stored map equals this one.
        """
        return {
            "model_name": self.model_name,
            "model_revision": self.model_revision or "",
            "layer": str(self.layer),
            "pooling": self.pooling,
            "max_length": str(self.max_length),
        }


@dataclass(frozen=True)
class ClusteringSettings:
    """
    How the vectors of one target word become sense ids.

    All time periods of that word are cut together, so a sense keeps one
    id from the earliest usage to the latest.
    """

    centering: bool
    linkage: str
    distance_threshold: float
    max_clusters: int
    min_cluster_size: int
    second_sense_enabled: bool
    second_sense_min_cosine: float
    second_sense_max_margin: float
    cluster_method: str = "agglomerative"
    knn_k: int = 15

    def with_threshold(self, distance_threshold: float) -> ClusteringSettings:
        """
        Return a copy that uses a different cosine-distance cut.

        Inputs:
            distance_threshold: Maximum cophenetic cosine distance allowed
                inside one sense cluster. The value is in the range 0 to 2.

        Outputs:
            A new ClusteringSettings. This object is left unchanged.
        """
        return replace(self, distance_threshold=distance_threshold)


@dataclass(frozen=True)
class DynamicsSettings:
    """
    How per-usage sense assignments become Subtask 1b change scores.

    Usages are grouped into ordered time periods, per-period sense
    distributions are smoothed and normalized, and consecutive-period
    Jensen-Shannon divergences are aggregated into one score per word.
    """

    n_periods: int = 10
    period_mode: str = "auto"
    period_boundaries: tuple[int, ...] | None = None
    smoothing_alpha: float = 0.5
    jsd_base: float = 2.0
    jsd_squared: bool = True
    aggregation: str = "mean"
    empty_period_policy: str = "skip"
    multi_sense_weighting: str = "fractional"


@dataclass(frozen=True)
class ProjectConfig:
    """The decisions that define one Subtask 1 run."""

    encoder: EncoderSettings
    clustering: ClusteringSettings
    default_language: str | None
    submission_header: bool
    skip_unaligned: bool
    dynamics: DynamicsSettings = DynamicsSettings()


_TOP_LEVEL_KEYS = {
    "model_name",
    "model_revision",
    "layer",
    "pooling",
    "max_length",
    "batch_size",
    "device",
    "centering",
    "linkage",
    "cluster_method",
    "knn_k",
    "distance_threshold",
    "max_clusters",
    "min_cluster_size",
    "second_sense",
    "dynamics",
    "default_language",
    "submission_header",
    "skip_unaligned",
}

_SECOND_SENSE_KEYS = {"enabled", "min_cosine", "max_margin"}

_DYNAMICS_KEYS = {
    "n_periods",
    "period_mode",
    "period_boundaries",
    "smoothing_alpha",
    "jsd_base",
    "jsd_squared",
    "aggregation",
    "empty_period_policy",
    "multi_sense_weighting",
}


def load_config(path: Path | str) -> ProjectConfig:
    """
    Read the YAML experiment file.

    Inputs:
        path: File such as configs/subtask1a.yaml.

    Outputs:
        A validated ProjectConfig.

    Raises:
        ConfigError: The file cannot be read, a key is unknown, or a
            value is outside the range the pipeline can run.
    """
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Could not read {config_path}: {exc}") from exc
    # safe_load parses the YAML document into dicts and scalars.
    # It does not build arbitrary Python objects from the file.
    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        raise ConfigError("The config file must contain a mapping.")
    return project_config_from_mapping(loaded)


def project_config_from_mapping(raw: dict) -> ProjectConfig:
    """
    Validate a configuration mapping.

    Inputs:
        raw: Keys from the YAML file. Missing operational keys use the
            defaults that match configs/subtask1a.yaml.

    Outputs:
        A ProjectConfig whose clustering threshold and encoder settings
        are safe to pass into the pipeline.
    """
    unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(f"Unknown config keys: {', '.join(unknown)}.")
    second_sense = _second_sense(raw.get("second_sense", {}))
    dynamics = _dynamics(raw.get("dynamics", {}))
    encoder = EncoderSettings(
        model_name=_text(raw, "model_name", "xlm-roberta-large"),
        model_revision=_optional_text(raw.get("model_revision")),
        layer=_layer(raw.get("layer", "last")),
        pooling=_choice(raw, "pooling", "mean", {"mean", "first"}),
        max_length=_int_in_range(raw, "max_length", 256, low=8, high=512),
        batch_size=_int_in_range(raw, "batch_size", 8, low=1, high=256),
        device=_device(raw.get("device", "auto")),
    )
    clustering = ClusteringSettings(
        centering=_bool(raw, "centering", True),
        linkage=_choice(raw, "linkage", "average", {"average", "complete"}),
        cluster_method=_choice(
            raw,
            "cluster_method",
            "agglomerative",
            {"agglomerative", "correlation", "knn_modularity"},
        ),
        knn_k=_int_in_range(raw, "knn_k", 15, low=2, high=200),
        distance_threshold=_float_in_range(
            raw, "distance_threshold", 0.5, low=0.0, high=2.0
        ),
        max_clusters=_int_in_range(raw, "max_clusters", 10, low=1, high=100),
        min_cluster_size=_int_in_range(raw, "min_cluster_size", 2, low=1, high=100),
        second_sense_enabled=second_sense["enabled"],
        second_sense_min_cosine=second_sense["min_cosine"],
        second_sense_max_margin=second_sense["max_margin"],
    )
    return ProjectConfig(
        encoder=encoder,
        clustering=clustering,
        default_language=_optional_text(raw.get("default_language")),
        submission_header=_bool(raw, "submission_header", True),
        skip_unaligned=_bool(raw, "skip_unaligned", False),
        dynamics=dynamics,
    )


def _second_sense(raw: object) -> dict[str, float | bool]:
    """
    Validate the optional second-sense block.

    Inputs:
        raw: The second_sense mapping, or an empty value when the block
            is absent.

    Outputs:
        enabled, min_cosine, and max_margin. The feature is off unless
        the file turns it on.
    """
    if raw in (None, {}):
        return {"enabled": False, "min_cosine": 0.55, "max_margin": 0.05}
    if not isinstance(raw, dict):
        raise ConfigError("second_sense must be a mapping.")
    unknown = sorted(set(raw) - _SECOND_SENSE_KEYS)
    if unknown:
        raise ConfigError(f"Unknown second_sense keys: {', '.join(unknown)}.")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError("second_sense.enabled must be true or false.")
    min_cosine = float(raw.get("min_cosine", 0.55))
    max_margin = float(raw.get("max_margin", 0.05))
    if not -1.0 <= min_cosine <= 1.0:
        raise ConfigError("second_sense.min_cosine must be from -1 to 1.")
    if max_margin < 0.0:
        raise ConfigError("second_sense.max_margin must be zero or positive.")
    return {
        "enabled": enabled,
        "min_cosine": min_cosine,
        "max_margin": max_margin,
    }


def _dynamics(raw: object) -> DynamicsSettings:
    """
    Validate the optional Subtask 1b dynamics block.

    Inputs:
        raw: The dynamics mapping, or None/empty when the block is absent.

    Outputs:
        A validated DynamicsSettings with small additive smoothing enabled
        by default.
    """
    if raw in (None, {}):
        return DynamicsSettings()
    if not isinstance(raw, dict):
        raise ConfigError("dynamics must be a mapping.")
    unknown = sorted(set(raw) - _DYNAMICS_KEYS)
    if unknown:
        raise ConfigError(f"Unknown dynamics keys: {', '.join(unknown)}.")
    n_periods = _int_in_range(raw, "n_periods", 10, low=2, high=100)
    period_mode = _choice(
        raw, "period_mode", "auto", {"auto", "grouping", "year_bins"}
    )
    boundaries = _period_boundaries(raw.get("period_boundaries"))
    smoothing_alpha = _float_in_range(
        raw, "smoothing_alpha", 0.5, low=0.0, high=100.0
    )
    jsd_base = _float_in_range(raw, "jsd_base", 2.0, low=1.000001, high=100.0)
    jsd_squared = _bool(raw, "jsd_squared", True)
    aggregation = _choice(raw, "aggregation", "mean", {"mean", "sum", "max"})
    empty_period_policy = _choice(
        raw, "empty_period_policy", "skip", {"skip", "uniform"}
    )
    multi_sense_weighting = _choice(
        raw, "multi_sense_weighting", "fractional", {"fractional", "unit"}
    )
    return DynamicsSettings(
        n_periods=n_periods,
        period_mode=period_mode,
        period_boundaries=boundaries,
        smoothing_alpha=smoothing_alpha,
        jsd_base=jsd_base,
        jsd_squared=jsd_squared,
        aggregation=aggregation,
        empty_period_policy=empty_period_policy,
        multi_sense_weighting=multi_sense_weighting,
    )


def _period_boundaries(value: object) -> tuple[int, ...] | None:
    """
    Validate optional interior year cutoffs for period binning.

    Inputs:
        value: None, or a strictly increasing sequence of integer years.
            K cutoffs split years into K + 1 periods via bisect_right.

    Outputs:
        Tuple of integer years, or None when absent.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError("dynamics.period_boundaries must be a non-empty list of integers.")
    parsed: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ConfigError("dynamics.period_boundaries entries must be integers.")
        parsed.append(item)
    if any(left >= right for left, right in zip(parsed, parsed[1:])):
        raise ConfigError("dynamics.period_boundaries must be strictly increasing.")
    return tuple(parsed)


def _layer(value: object) -> str | int:
    """
    Validate the transformer layer used for the target vector.

    Inputs:
        value: "last", "mean_last_4", or a non-zero layer number.
            Positive numbers count transformer layers, with 1 as the
            first layer above the embeddings.

    Outputs:
        The same specifier when it is one of those forms.
    """
    if value in {"last", "mean_last_4"}:
        return str(value)
    if isinstance(value, int) and not isinstance(value, bool) and value != 0:
        return value
    raise ConfigError(
        "layer must be 'last', 'mean_last_4', or a non-zero integer."
    )


def _device(value: object) -> str:
    """
    Validate the torch device name.

    Inputs:
        value: "auto", "cpu", "mps", or a CUDA device such as "cuda" or "cuda:0".

    Outputs:
        The device string stored on EncoderSettings.
    """
    if not isinstance(value, str):
        raise ConfigError("device must be a string.")
    if value == "auto" or value == "cpu" or value == "mps" or value.startswith("cuda"):
        return value
    raise ConfigError("device must be 'auto', 'cpu', 'mps', or a cuda device.")


def _text(raw: dict, key: str, default: str) -> str:
    """
    Read a non-empty string setting.

    Inputs:
        raw: Config mapping.
        key: Field name.
        default: Value used when the key is absent.

    Outputs:
        The stripped string.
    """
    value = raw.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{key} must be a non-empty string.")
    return value.strip()


def _optional_text(value: object) -> str | None:
    """
    Read a string that may be absent.

    Inputs:
        value: None, an empty string, or text.

    Outputs:
        None when the setting is unused, otherwise the stripped text.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError("Optional text settings must be strings or null.")
    stripped = value.strip()
    return stripped or None


def _choice(raw: dict, key: str, default: str, allowed: set[str]) -> str:
    """
    Read an enumeration setting.

    Inputs:
        raw: Config mapping.
        key: Field name.
        default: Value used when the key is absent.
        allowed: Legal values.

    Outputs:
        The selected value.
    """
    value = raw.get(key, default)
    if value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ConfigError(f"{key} must be one of: {choices}.")
    return str(value)


def _bool(raw: dict, key: str, default: bool) -> bool:
    """
    Read a boolean setting.

    Inputs:
        raw: Config mapping.
        key: Field name.
        default: Value used when the key is absent.

    Outputs:
        The boolean value. Strings are not accepted, so a typo cannot
        silently become True.
    """
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{key} must be true or false.")
    return value


def _int_in_range(raw: dict, key: str, default: int, low: int, high: int) -> int:
    """
    Read an integer setting inside an inclusive range.

    Inputs:
        raw: Config mapping.
        key: Field name.
        default: Value used when the key is absent.
        low: Smallest accepted value.
        high: Largest accepted value.

    Outputs:
        The integer value.
    """
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{key} must be an integer.")
    if not low <= value <= high:
        raise ConfigError(f"{key} must be from {low} to {high}.")
    return value


def _float_in_range(
    raw: dict, key: str, default: float, low: float, high: float
) -> float:
    """
    Read a real-valued setting inside an inclusive range.

    Inputs:
        raw: Config mapping.
        key: Field name.
        default: Value used when the key is absent.
        low: Smallest accepted value.
        high: Largest accepted value.

    Outputs:
        The value as a float.
    """
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{key} must be a number.")
    number = float(value)
    if not low <= number <= high:
        raise ConfigError(f"{key} must be from {low} to {high}.")
    return number
