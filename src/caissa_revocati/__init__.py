"""Caissa Revocati: multi-style chess behavioral cloning package."""

from caissa_revocati.config import (
    DataConfig,
    FilteringConfig,
    PathsConfig,
    PlayerConfig,
    SplitConfig,
    load_data_config,
    validate_data_config,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DataConfig",
    "FilteringConfig",
    "PathsConfig",
    "PlayerConfig",
    "SplitConfig",
    "load_data_config",
    "validate_data_config",
]
