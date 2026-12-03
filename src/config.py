"""Configuration loading and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config and resolve relative paths against the project root."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "default.yaml"
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()

    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    data_cfg = cfg["data"]
    data_dir = Path(data_cfg["data_dir"])
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()
    data_cfg["data_dir"] = str(data_dir)

    splits_csv = Path(data_cfg["splits_csv"])
    if not splits_csv.is_absolute():
        splits_csv = (PROJECT_ROOT / splits_csv).resolve()
    data_cfg["splits_csv"] = str(splits_csv)

    out_cfg = cfg["output"]
    artifacts_dir = Path(out_cfg["artifacts_dir"])
    if not artifacts_dir.is_absolute():
        artifacts_dir = (PROJECT_ROOT / artifacts_dir).resolve()
    out_cfg["artifacts_dir"] = str(artifacts_dir)

    ckpt_path = Path(out_cfg["checkpoint_path"])
    if not ckpt_path.is_absolute():
        ckpt_path = (PROJECT_ROOT / ckpt_path).resolve()
    out_cfg["checkpoint_path"] = str(ckpt_path)

    return cfg
