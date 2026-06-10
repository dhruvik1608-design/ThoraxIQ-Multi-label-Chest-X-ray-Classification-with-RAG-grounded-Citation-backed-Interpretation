"""Configuration loading.

Loads ``configs/default.yaml`` as the base, optionally merges a user-supplied
YAML file on top, then applies command-line ``key=value`` overrides. Returns an
OmegaConf object supporting dot access (``cfg.data.batch_size``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[Iterable[str]] = None,
) -> DictConfig:
    """Build the effective config.

    Parameters
    ----------
    config_path : optional path to a YAML file whose values override the defaults.
    overrides   : iterable of ``dotted.key=value`` strings (e.g. from argparse).
    """
    cfg = OmegaConf.load(DEFAULT_CONFIG)
    if config_path is not None and Path(config_path).resolve() != DEFAULT_CONFIG:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg  # type: ignore[return-value]


def resolve_path(path_str: str) -> Path:
    """Resolve a config path: absolute paths kept as-is, relative ones anchored
    to the project root so scripts work from any working directory."""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
